"""Record 128 paired trajectories for 4 representative paradigms:
  1. cv_kf_pid    (Classical fixed-offset)
  2. residual_ppo (Strongest external RL baseline)
  3. cv_vis_cbf   (Classical Visibility+CBF prior, no RL)
  4. bart_no_imm  (BART-CV, Ours)
under both DR+Occlusion (6 cyl) and Unseen 9-Cylinder OOD, then automatically
select the most visually distinctive golden episodes for Fig. 4 and Fig. 5.
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
for _cand in [
    _HERE.parents[4] / "aerospace-rl-benchmark",
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]:
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

import environments.multirotor.track_env as track_env_mod
from algorithms.baselines.baselines import QuadXTrackKFBaseline
from algorithms.train_utils import RslVecEnv
from bart_core import BARTEnvWrapper, IMMVisCBFController
from environments.common.plant import TensorRandom
from environments.multirotor import QuadXTrackEnv
import run_eval_suite as res

NUM_ENVS = 128
SEED = 1001
METHODS = ["cv_kf_pid", "residual_ppo", "cv_vis_cbf", "bart_rh"]


def record_regime(regime: str, stress: str, out_dir: Path, prior_kwargs: dict, ckpt_root: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in METHODS:
        use_res = (m == "residual_ppo")
        env = QuadXTrackEnv(num_envs=NUM_ENVS, backend="gpu", seed=SEED, residual=use_res, domain_randomize=True)
        _, cur_occ = res._configure_stress(env, stress, SEED)

        is_classical = m in ("cv_kf_pid", "cv_vis_cbf")
        ctrl, bw, pol = None, None, None
        if m == "cv_kf_pid":
            ctrl = QuadXTrackKFBaseline(env)
        elif m == "cv_vis_cbf":
            ctrl = IMMVisCBFController(env, single_cv=True, **prior_kwargs)
            ctrl.set_occluders(cur_occ)
        elif m == "bart_rh":
            bw = BARTEnvWrapper(env, alpha_res=0.35, use_vis_cbf=True, single_cv=True, include_uncertainty=True, receding_horizon=True, prior_kwargs=prior_kwargs)
            bw.prior.set_occluders(cur_occ)
            pol, _ = res._load_rsl_policy(ckpt_root / m / "seed_7", RslVecEnv(bw))
        else:
            pol, _ = res._load_rsl_policy(ckpt_root / m / "seed_7", RslVecEnv(env))

        torch.manual_seed(SEED)
        env._seed = SEED
        env._dr_counter = 0
        env.plant.rng = TensorRandom(NUM_ENVS, env.device, SEED)
        env.sensor_rng = TensorRandom(NUM_ENVS, env.device, SEED + 7919)
        env.reset()

        if is_classical:
            ctrl.reset_idx(torch.ones(NUM_ENVS, device=env.device, dtype=torch.bool))
            obs = env.get_observations()
        elif bw is not None:
            bw.prior.reset_idx(torch.ones(NUM_ENVS, device=env.device, dtype=torch.bool))
            bw._refresh_from_raw(env.get_observations())
            obs = bw.get_observations()
        else:
            obs = env.get_observations()

        uav_pos, tgt_pos, vis_arr, done_arr = [], [], [], []
        with torch.no_grad():
            for _ in range(1200):
                p_cur = env.plant.state()[0].detach().cpu().numpy()
                t_cur = env.target_pos.detach().cpu().numpy()
                raw_o = env.get_observations()["policy"]
                v_cur = (raw_o[:, 24] > 0.5).detach().cpu().numpy()
                uav_pos.append(p_cur)
                tgt_pos.append(t_cur)
                vis_arr.append(v_cur)
                if is_classical:
                    a = ctrl.actions(obs)
                    obs, _, term, trunc, _ = env.step(a)
                    ctrl.reset_idx(term | trunc)
                elif bw is not None:
                    a = pol(obs)
                    obs, _, term, trunc, _ = bw.step(a)
                else:
                    a = pol(obs)
                    obs, _, term, trunc, _ = env.step(a)
                done_arr.append((term | trunc).detach().cpu().numpy())

        np.savez_compressed(
            out_dir / f"{regime}_{m}.npz",
            uav_pos=np.asarray(uav_pos, dtype=np.float32),
            tgt_pos=np.asarray(tgt_pos, dtype=np.float32),
            vis=np.asarray(vis_arr, dtype=bool),
            done=np.asarray(done_arr, dtype=bool),
            occluders=np.asarray(cur_occ, dtype=np.float32),
        )
        print(f"[OK] Saved {regime}_{m}.npz", flush=True)
        env.close()


if __name__ == "__main__":
    root = Path("papers/quadx_track/experiments/results")
    prior_kwargs = json.loads((root / "E1_TUNING/imm_vis_cbf_tuning.json").read_text())["selected"]
    out_dir = root / "TRAJ_GOLDEN"
    record_regime("drocc", "none", out_dir, prior_kwargs, root / "CKPTS")
    record_regime("ood9", "ood_9cyl", out_dir, prior_kwargs, root / "CKPTS")
