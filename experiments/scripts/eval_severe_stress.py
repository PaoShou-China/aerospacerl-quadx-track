"""Zero-shot severe plant-mismatch (battery sag) and steady crosswind stress test (E4d/E4e)."""

import argparse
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
from environments.common.disturbances import WindDisturbance
from environments.common.plant import TensorRandom
from environments.multirotor import QuadXTrackEnv
import run_eval_suite as res

STRESS_SPECS = {
    "sag_wind": {
        "param_mismatch": {"thrust": 0.72, "mass": 1.15},
        "domain_randomize": False,
        "steady_wind": [2.5, 0.0, 0.0],
        "dryden": 0.6,
    },
    "heavy_wind": {
        "param_mismatch": None,
        "domain_randomize": True,
        "steady_wind": [4.0, 1.5, 0.0],
        "dryden": 0.6,
    },
}


def eval_one(method, ckpt_dir, prior_kwargs, test_seeds, num_envs, spec):
    use_residual = method == "residual_ppo"
    env = QuadXTrackEnv(
        num_envs=num_envs,
        backend="gpu",
        seed=test_seeds[0],
        residual=use_residual,
        domain_randomize=spec["domain_randomize"],
        param_mismatch=spec["param_mismatch"],
    )
    sw_vec = torch.tensor(spec["steady_wind"], device=env.device, dtype=torch.float32).unsqueeze(0)
    state_box = {"wind": None}
    orig_cs = env._control_step

    def _wrapped_cs(restore):
        active_before = ~(env.terminated | env.truncated)
        orig_cs(restore)
        p, q, v, w = env.plant.state()
        wv = sw_vec.expand_as(v)
        if state_box["wind"] is not None:
            wv = wv + state_box["wind"].step().to(v.dtype)
        dv = 0.35 * wv * (env.dt / env.inner_steps)
        env.plant.set_state(p, q, torch.where(active_before[:, None], v + dv, v), w)

    env._control_step = _wrapped_cs

    is_classical = method in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf")
    bart_wrapper = None
    ctrl = None
    policy = None
    if method == "cv_kf_pid":
        ctrl = QuadXTrackKFBaseline(env)
    elif method == "imm_vis_cbf":
        ctrl = IMMVisCBFController(env, **prior_kwargs)
    elif method == "cv_vis_cbf":
        ctrl = IMMVisCBFController(env, single_cv=True, **prior_kwargs)
    else:
        if method.startswith("bart"):
            bart_wrapper = BARTEnvWrapper(
                env,
                alpha_res=0.35,
                use_vis_cbf=True,
                single_cv=(method == "bart_no_imm"),
                include_uncertainty=True,
                prior_kwargs=prior_kwargs,
            )
            vec_env = RslVecEnv(bart_wrapper)
        else:
            vec_env = RslVecEnv(env)
        policy, _ = res._load_rsl_policy(ckpt_dir, vec_env)

    rows = []
    for s in test_seeds:
        state_box["wind"] = (
            WindDisturbance(num_envs, env.device, seed=s + 313, dryden=spec["dryden"], severity="moderate", dt=env.dt, model="dryden")
            if spec["dryden"] > 0
            else None
        )
        if state_box["wind"] is not None:
            state_box["wind"].reset(torch.ones(num_envs, device=env.device, dtype=torch.bool))
        torch.manual_seed(s)
        env._seed = s
        env._dr_counter = 0
        env.plant.rng = TensorRandom(num_envs, env.device, s)
        env.sensor_rng = TensorRandom(num_envs, env.device, s + 7919)
        env.reset()
        if is_classical:
            ctrl.reset_idx(torch.ones(num_envs, device=env.device, dtype=torch.bool))
            obs = env.get_observations()
        elif bart_wrapper is not None:
            bart_wrapper.prior.reset_idx(torch.ones(num_envs, device=env.device, dtype=torch.bool))
            bart_wrapper._refresh_from_raw(env.get_observations())
            obs = bart_wrapper.get_observations()
        else:
            obs = env.get_observations()

        ep0 = float(env.completed_episodes.sum().item())
        suc0 = float(env.completed_successes.sum().item())
        m0 = {k: v.clone() for k, v in env.completed_metrics.items()}
        with torch.no_grad():
            for _ in range(1205):
                if is_classical:
                    a = ctrl.actions(obs)
                    obs, _, term, trunc, _ = env.step(a)
                    ctrl.reset_idx(term | trunc)
                elif bart_wrapper is not None:
                    a = policy(obs)
                    obs, _, _, _, _ = bart_wrapper.step(a)
                else:
                    a = policy(obs)
                    obs, _, _, _, _ = env.step(a)
                if float(env.completed_episodes.sum().item()) - ep0 >= num_envs:
                    break
        ep = max(float(env.completed_episodes.sum().item()) - ep0, 1.0)
        suc = float(env.completed_successes.sum().item()) - suc0
        dm = {k: float((env.completed_metrics[k] - m0[k]).sum().item()) / ep for k in m0}
        rows.append({
            "test_seed": s,
            "success_rate": suc / ep,
            "visible_fraction": dm.get("visible_fraction", 0.0),
            "max_dropout_seconds": dm.get("max_dropout_seconds", 0.0),
            "track_error": dm.get("track_error", 0.0),
            "collision_rate": dm.get("collisions", 0.0),
            "occlusion_steps": dm.get("occlusion_steps", 0.0),
            "fov_loss_steps": dm.get("fov_loss_steps", 0.0),
        })
    env.close()
    keys = ["success_rate", "visible_fraction", "max_dropout_seconds", "track_error", "collision_rate", "occlusion_steps", "fov_loss_steps"]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    agg["seed_rows"] = rows
    return agg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--methods", nargs="+", default=["cv_kf_pid", "cv_vis_cbf", "bart_no_imm"])
    p.add_argument("--ckpt-root", type=Path, default=Path("papers/quadx_track/experiments/results/CKPTS"))
    p.add_argument("--prior-json", type=Path, default=Path("papers/quadx_track/experiments/results/E1_TUNING/imm_vis_cbf_tuning.json"))
    p.add_argument("--out", type=Path, default=Path("papers/quadx_track/experiments/results/E4_ROBUST/e4_severe.json"))
    args = p.parse_args()

    prior_kwargs = json.loads(args.prior_json.read_text())["selected"]
    test_seeds = [1001] if args.pilot else [1001, 1002, 1003]
    train_seeds = [7] if args.pilot else [7, 13, 21]

    out_data = {"results": {}}
    for st_name, spec in STRESS_SPECS.items():
        out_data["results"][st_name] = {}
        for m in args.methods:
            if m in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf"):
                res_m = eval_one(m, None, prior_kwargs, test_seeds, 128, spec)
                rows = res_m["seed_rows"]
                summary = {
                    k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
                    for k in res_m if k != "seed_rows"
                }
                out_data["results"][st_name][m] = {"method": m, "per_seed": rows, "summary": summary}
            else:
                pts = []
                for ts in train_seeds:
                    cdir = args.ckpt_root / m / f"seed_{ts}"
                    if not (cdir / "checkpoint.pt").exists():
                        continue
                    pts.append(eval_one(m, cdir, prior_kwargs, test_seeds, 128, spec))
                keys = ["success_rate", "visible_fraction", "max_dropout_seconds", "track_error", "collision_rate", "occlusion_steps", "fov_loss_steps"]
                summary = {
                    k: {"mean": float(np.mean([r[k] for r in pts])), "std": float(np.std([r[k] for r in pts], ddof=1)) if len(pts) > 1 else 0.0}
                    for k in keys
                }
                out_data["results"][st_name][m] = {"method": m, "n_seeds": len(pts), "per_train_seed": pts, "summary": summary}
            s = out_data["results"][st_name][m]["summary"]
            print(
                f"[E4-SEV {st_name:10s} | {m:12s}] succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                f"vis={s['visible_fraction']['mean']*100:5.1f}% coll={s['collision_rate']['mean']*100:4.1f}% "
                f"maxD={s['max_dropout_seconds']['mean']:.2f}s",
                flush=True,
            )

    if not args.pilot:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print("Saved severe stress results to", args.out, flush=True)


if __name__ == "__main__":
    main()
