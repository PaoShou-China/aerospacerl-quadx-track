"""Comprehensive held-out evaluation suite for QUADX-TRACK-TAES-2026 (E2–E6).

Evaluates classical controllers (cv_kf_pid, imm_vis_cbf) and trained rsl_rl
checkpoints (ppo_scratch, bc_ppo, residual_ppo, bart, bart_no_imm,
bart_no_viscbf, bart_no_unc) deterministically on held-out test seeds
{1001, 1002, 1003} (256 envs each = 768 test episodes per checkpoint).

Also supports:
  - E4 robustness stress tests (sensor noise, MIL-F-8785C Dryden wind, 1.5x target agility)
  - E5 OOD generalization (unseen 9-cylinder layout, rapid evasive target)
  - E6 40 Hz real-time latency benchmark (CPU single-env & GPU batched)
  - Representative trajectory export (traj_showcase.npz)
"""

import argparse
import json
import math
import sys
import time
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

import environments.multirotor.track_env as track_env_mod  # noqa: E402
from algorithms.baselines.baselines import QuadXTrackKFBaseline  # noqa: E402
from algorithms.train_utils import RslVecEnv  # noqa: E402
from bart_core import BARTEnvWrapper, IMMVisCBFController  # noqa: E402
from environments.common.disturbances import WindDisturbance  # noqa: E402
from environments.common.plant import TensorRandom  # noqa: E402
from environments.multirotor import QuadXTrackEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

# Unseen 9-cylinder OOD layout (adds 3 taller cylinders closer to center)
OOD_OCCLUDERS_9 = track_env_mod.OCCLUDERS + (
    (2.5, -2.0, 0.9, 6.4),
    (-2.5, -2.5, 0.9, 6.2),
    (0.5, 4.5, 1.0, 6.8),
)


def _load_rsl_policy(ckpt_dir: Path, vec_env):
    """Load deterministic inference policy from rsl_rl checkpoint.pt."""
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    rsl_cfg = cfg.get("rsl_rl", cfg)
    runner = OnPolicyRunner(vec_env, rsl_cfg, log_dir=None, device=str(vec_env.device))
    runner.load(str(ckpt_dir / "checkpoint.pt"))
    policy = runner.get_inference_policy(device=str(vec_env.device))
    return policy, cfg


def _configure_stress(env: QuadXTrackEnv, stress: str, seed: int):
    """Apply non-invasive E4/E5 stress condition on an existing QuadXTrackEnv."""
    # Restore defaults first
    track_env_mod.OCCLUDERS = (
        (4.5, 3.0, 1.0, 5.0),
        (-3.5, 5.5, 1.2, 6.0),
        (6.0, -4.0, 1.0, 4.5),
        (-6.0, -3.0, 1.1, 5.5),
        (1.0, -6.5, 1.0, 4.0),
        (-1.5, 8.5, 1.0, 6.5),
    )
    track_env_mod.POS_NOISE_STD = 0.15
    track_env_mod.SEG_SPEED_MIN, track_env_mod.SEG_SPEED_MAX = 0.4, 1.2
    track_env_mod.SEG_TURN_MIN, track_env_mod.SEG_TURN_MAX = 0.3, 1.0
    track_env_mod.SEG_DURATION_MIN, track_env_mod.SEG_DURATION_MAX = 2.0, 5.0
    wind = None

    if stress == "noise_030":
        track_env_mod.POS_NOISE_STD = 0.30
    elif stress == "noise_045":
        track_env_mod.POS_NOISE_STD = 0.45
    elif stress == "dryden_03":
        wind = WindDisturbance(
            env.num_envs, env.device, seed=seed + 313, dryden=0.3, severity="moderate", dt=env.dt, model="dryden"
        )
    elif stress == "dryden_06":
        wind = WindDisturbance(
            env.num_envs, env.device, seed=seed + 313, dryden=0.6, severity="moderate", dt=env.dt, model="dryden"
        )
    elif stress == "agile_15x":
        track_env_mod.SEG_SPEED_MIN, track_env_mod.SEG_SPEED_MAX = 0.6, 1.8
        track_env_mod.SEG_TURN_MIN, track_env_mod.SEG_TURN_MAX = 0.45, 1.5
    elif stress == "ood_9cyl":
        track_env_mod.OCCLUDERS = OOD_OCCLUDERS_9
    elif stress == "ood_evasive":
        track_env_mod.SEG_DURATION_MIN, track_env_mod.SEG_DURATION_MAX = 1.2, 2.5
        track_env_mod.SEG_SPEED_MIN, track_env_mod.SEG_SPEED_MAX = 0.5, 1.5
        track_env_mod.SEG_TURN_MIN, track_env_mod.SEG_TURN_MAX = 0.5, 1.3

    return wind, track_env_mod.OCCLUDERS


def eval_one_runner(
    method: str,
    ckpt_dir: Path | None,
    prior_kwargs: dict,
    test_seeds: list[int],
    num_envs: int,
    domain_randomize: bool,
    stress: str = "none",
    backend: str = "gpu",
    record_traj: Path | None = None,
):
    """Evaluate one method (classical or single trained checkpoint) over test_seeds."""
    use_residual_env = method == "residual_ppo"
    env = QuadXTrackEnv(
        num_envs=num_envs,
        backend=backend,
        seed=test_seeds[0],
        residual=use_residual_env,
        domain_randomize=domain_randomize,
    )

    # Hook _control_step for cylinder/ground collision split & optional Dryden wind gust
    state_box = {"cyl": 0, "gnd": 0, "wind": None}
    orig_cs = env._control_step

    def _wrapped_cs(restore):
        active_before = ~(env.terminated | env.truncated)
        orig_cs(restore)
        # Apply Dryden gust velocity perturbation scaled to Crazyflie 27 g drag response
        if state_box["wind"] is not None:
            w_vel = state_box["wind"].step()  # (N, 3) m/s
            # Linear aerodynamic drag acceleration dv = c_d * w_vel * dt_ctrl
            # Crazyflie drag-to-mass ratio ~ 0.35 s^-1 (realistic micro-UAV gust coupling)
            p, q, v, w = env.plant.state()
            dv = 0.35 * w_vel.to(v.dtype) * (env.dt / env.inner_steps)
            v_new = torch.where(active_before[:, None], v + dv, v)
            env.plant.set_state(p, q, v_new, w)
        newly_term = env.terminated & active_before
        if bool(newly_term.any()):
            p = env.plant.state()[0]
            state_box["cyl"] += int((track_env_mod._cylinder_collision(p) & newly_term).sum().item())
            state_box["gnd"] += int((env.plant.ground_contact & newly_term).sum().item())

    env._control_step = _wrapped_cs

    # Build controller or RL wrapper + policy
    is_classical = method in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf", "rh_vis_cbf")
    bart_wrapper = None
    ctrl = None
    policy = None

    if method == "cv_kf_pid":
        ctrl = QuadXTrackKFBaseline(env)
    elif method == "imm_vis_cbf":
        ctrl = IMMVisCBFController(env, **prior_kwargs)
    elif method == "cv_vis_cbf":
        ctrl = IMMVisCBFController(env, single_cv=True, **prior_kwargs)
    elif method == "rh_vis_cbf":
        ctrl = IMMVisCBFController(env, single_cv=True, receding_horizon=True, **prior_kwargs)
    else:
        assert ckpt_dir is not None and (ckpt_dir / "checkpoint.pt").exists(), f"Missing ckpt: {ckpt_dir}"
        if method.startswith("bart"):
            bart_wrapper = BARTEnvWrapper(
                env,
                alpha_res=0.35,
                use_vis_cbf=(method != "bart_no_viscbf"),
                single_cv=(method in ("bart_no_imm", "bart_cv_v2", "bart_rh")),
                include_uncertainty=(method != "bart_no_unc"),
                prior_kwargs=prior_kwargs,
                dp_scale=(3.5, 3.5, 2.5) if method == "bart_cv_v2" else (2.0, 2.0, 1.8),
                receding_horizon=(method == "bart_rh"),
            )
            vec_env = RslVecEnv(bart_wrapper)
        else:
            vec_env = RslVecEnv(env)
        policy, _ = _load_rsl_policy(ckpt_dir, vec_env)

    seed_rows = []
    traj_saved = False
    for s in test_seeds:
        wind, cur_occ = _configure_stress(env, stress, s)
        state_box["wind"] = wind
        if wind is not None:
            wind.reset(torch.ones(num_envs, device=env.device, dtype=torch.bool))
        if method in ("imm_vis_cbf", "cv_vis_cbf", "rh_vis_cbf"):
            ctrl.set_occluders(cur_occ)
        elif bart_wrapper is not None:
            bart_wrapper.prior.set_occluders(cur_occ)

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
        ret0 = float(env.completed_returns.sum().item())
        m0 = {k: v.clone() for k, v in env.completed_metrics.items()}
        cyl0, gnd0 = state_box["cyl"], state_box["gnd"]

        # Optional trajectory recording on first test seed (first 16 envs)
        do_traj = record_traj is not None and not traj_saved
        if do_traj:
            K_rec = min(16, num_envs)
            t_uav, t_tgt, t_vis, t_occ, t_fov, t_done = [], [], [], [], [], []

        effort_sum = 0.0
        effort_cnt = 0
        steps = 0
        with torch.no_grad():
            while steps < 1300:
                if is_classical:
                    act = ctrl.actions(obs)
                    obs, _, term, trunc, _ = env.step(act)
                    ctrl.reset_idx(term | trunc)
                elif bart_wrapper is not None:
                    delta = policy(obs)
                    obs, _, term, trunc, _ = bart_wrapper.step(delta)
                else:
                    act = policy(obs)
                    obs, _, term, trunc, _ = env.step(act)
                effort_sum += float(env.action.square().sum(dim=-1).mean().item())
                effort_cnt += 1

                if do_traj and steps < 1200:
                    p_u = env.plant.state()[0][:K_rec].detach().cpu().numpy()
                    p_t = env.target_pos[:K_rec].detach().cpu().numpy()
                    t_uav.append(p_u)
                    t_tgt.append(p_t)
                    t_vis.append(env.vis[:K_rec].detach().cpu().numpy())
                    t_occ.append(env.ep_occlusion[:K_rec].detach().cpu().numpy())
                    t_fov.append(env.ep_fov_loss[:K_rec].detach().cpu().numpy())
                    t_done.append((term | trunc)[:K_rec].detach().cpu().numpy())

                steps += 1
                if float(env.completed_episodes.sum().item()) - ep0 >= num_envs:
                    break

        if do_traj:
            record_traj.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                record_traj,
                uav_pos=np.asarray(t_uav, dtype=np.float32),
                tgt_pos=np.asarray(t_tgt, dtype=np.float32),
                vis=np.asarray(t_vis, dtype=np.bool_),
                cum_occ=np.asarray(t_occ, dtype=np.float32),
                cum_fov=np.asarray(t_fov, dtype=np.float32),
                done=np.asarray(t_done, dtype=np.bool_),
                occluders=np.asarray(cur_occ, dtype=np.float32),
            )
            traj_saved = True

        eps = float(env.completed_episodes.sum().item()) - ep0
        succ = float(env.completed_successes.sum().item()) - suc0
        mean_ret = (float(env.completed_returns.sum().item()) - ret0) / max(eps, 1.0)
        m = {k: float((v - m0[k]).item()) / max(eps, 1.0) for k, v in env.completed_metrics.items()}
        seed_rows.append(
            {
                "test_seed": s,
                "episodes": int(eps),
                "success_rate": succ / max(eps, 1.0),
                "mean_return": mean_ret,
                "visible_fraction": m["visible_fraction"],
                "lost_seconds": m["lost_seconds"],
                "max_dropout_seconds": m["max_dropout_seconds"],
                "track_error": m["track_error"],
                "flight_distance": m["flight_distance"],
                "collision_rate": m["collisions"],
                "cyl_collision_rate": (state_box["cyl"] - cyl0) / max(eps, 1.0),
                "gnd_collision_rate": (state_box["gnd"] - gnd0) / max(eps, 1.0),
                "oob_rate": m["out_of_bounds"],
                "timeout_fail_rate": m["timeouts"],
                "fov_loss_steps": m["fov_loss_steps"],
                "range_loss_steps": m["range_loss_steps"],
                "occlusion_steps": m["occlusion_steps"],
                "control_effort": effort_sum / max(effort_cnt, 1),
            }
        )

    env.close()
    # Restore module defaults
    _configure_stress(env, "none", 0)
    keys = [
        "success_rate", "mean_return", "visible_fraction", "lost_seconds",
        "max_dropout_seconds", "track_error", "flight_distance", "collision_rate",
        "cyl_collision_rate", "gnd_collision_rate", "oob_rate", "timeout_fail_rate",
        "fov_loss_steps", "range_loss_steps", "occlusion_steps", "control_effort",
    ]
    agg = {k: float(np.mean([r[k] for r in seed_rows])) for k in keys}
    agg["seed_rows"] = seed_rows
    return agg


def benchmark_latency_e6(ckpt_root: Path, prior_kwargs: dict, out_path: Path, e6_device: str = "cpu"):
    """E6: Measure per-step online inference latency (CPU single-env or GPU batched)."""
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for device_name in [e6_device]:
        num_envs = 1 if device_name == "cpu" else 256
        env = QuadXTrackEnv(num_envs=num_envs, backend=device_name, seed=1001, domain_randomize=False)
        raw_obs = env.get_observations()
        results[device_name] = {}

        # 1. cv_kf_pid
        c1 = QuadXTrackKFBaseline(env)
        c1.reset_idx(torch.ones(num_envs, device=env.device, dtype=torch.bool))
        for _ in range(50):
            c1.actions(raw_obs)
        times = []
        with torch.no_grad():
            for _ in range(500):
                if device_name == "gpu":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                c1.actions(raw_obs)
                if device_name == "gpu":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        results[device_name]["cv_kf_pid"] = {
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
        }

        # 2. imm_vis_cbf
        c2 = IMMVisCBFController(env, **prior_kwargs)
        c2.reset_idx(torch.ones(num_envs, device=env.device, dtype=torch.bool))
        for _ in range(50):
            c2.actions(raw_obs)
        times = []
        with torch.no_grad():
            for _ in range(500):
                if device_name == "gpu":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                c2.actions(raw_obs)
                if device_name == "gpu":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        results[device_name]["imm_vis_cbf"] = {
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)),
        }

        # 3. BART full (M1 + M2 + M3 MLP)
        bart_ckpt = ckpt_root / "bart" / "seed_7"
        if (bart_ckpt / "checkpoint.pt").exists():
            bw = BARTEnvWrapper(env, alpha_res=0.35, prior_kwargs=prior_kwargs)
            vec_env = RslVecEnv(bw)
            pol, _ = _load_rsl_policy(bart_ckpt, vec_env)
            for _ in range(50):
                bw._refresh_from_raw(raw_obs)
                _ = pol(bw.get_observations())
            times = []
            with torch.no_grad():
                for _ in range(500):
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    bw._refresh_from_raw(raw_obs)
                    delta = pol(bw.get_observations()).clamp(-1.0, 1.0)
                    dp_res = delta[:, :3] * torch.tensor((2.0, 2.0, 1.8), device=env.device, dtype=delta.dtype)
                    dt_res = delta[:, 3] * 0.14
                    _ = bw.prior.compute_action_from_belief(raw_obs, dp_res=dp_res, dt_res=dt_res)
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
            results[device_name]["bart"] = {
                "mean_ms": float(np.mean(times)),
                "p95_ms": float(np.percentile(times, 95)),
                "p99_ms": float(np.percentile(times, 99)),
            }

        # 3b. BART-CV (single-model CV-KF + Vis-CBF + M3 MLP)
        bart_cv_ckpt = ckpt_root / "bart_no_imm" / "seed_7"
        if (bart_cv_ckpt / "checkpoint.pt").exists():
            bw_cv = BARTEnvWrapper(env, alpha_res=0.35, single_cv=True, prior_kwargs=prior_kwargs)
            vec_env_cv = RslVecEnv(bw_cv)
            pol_cv, _ = _load_rsl_policy(bart_cv_ckpt, vec_env_cv)
            for _ in range(50):
                bw_cv._refresh_from_raw(raw_obs)
                _ = pol_cv(bw_cv.get_observations())
            times = []
            with torch.no_grad():
                for _ in range(500):
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    bw_cv._refresh_from_raw(raw_obs)
                    delta = pol_cv(bw_cv.get_observations()).clamp(-1.0, 1.0)
                    dp_res = delta[:, :3] * torch.tensor((2.0, 2.0, 1.8), device=env.device, dtype=delta.dtype)
                    dt_res = delta[:, 3] * 0.14
                    _ = bw_cv.prior.compute_action_from_belief(raw_obs, dp_res=dp_res, dt_res=dt_res)
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
            results[device_name]["bart_no_imm"] = {
                "mean_ms": float(np.mean(times)),
                "p95_ms": float(np.percentile(times, 95)),
                "p99_ms": float(np.percentile(times, 99)),
            }

        # 4. bc_ppo (pure MLP)
        bc_ckpt = ckpt_root / "bc_ppo" / "seed_7"
        if (bc_ckpt / "checkpoint.pt").exists():
            vec_env = RslVecEnv(env)
            pol, _ = _load_rsl_policy(bc_ckpt, vec_env)
            for _ in range(50):
                _ = pol(raw_obs)
            times = []
            with torch.no_grad():
                for _ in range(500):
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = pol(raw_obs)
                    if device_name == "gpu":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
            results[device_name]["bc_ppo"] = {
                "mean_ms": float(np.mean(times)),
                "p95_ms": float(np.percentile(times, 95)),
                "p99_ms": float(np.percentile(times, 99)),
            }

        env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("E6 Latency benchmark saved to", out_path, flush=True)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["e2", "e3", "e4", "e5", "e6", "traj"])
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--prior-json", type=Path, default=None)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[7, 13, 21, 42, 77])
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--methods", type=str, nargs="+", default=None)
    parser.add_argument("--e6-device", type=str, default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prior_kwargs = dict(z_clear=0.75, k_unc_z=0.90, r_safe=0.40, ref_alpha=0.35, vel_decay_lost=0.65)
    if args.prior_json is not None and args.prior_json.exists():
        data = json.loads(args.prior_json.read_text())
        if "selected" in data:
            prior_kwargs.update(data["selected"])

    if args.suite == "e6":
        benchmark_latency_e6(args.ckpt_root, prior_kwargs, args.out, e6_device=args.e6_device)
        return

    if args.suite == "traj":
        out_dir = args.out
        out_dir.mkdir(parents=True, exist_ok=True)
        for m in (args.methods or ["cv_kf_pid", "imm_vis_cbf", "bart"]):
            cdir = None if m in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf") else (args.ckpt_root / m / "seed_7")
            eval_one_runner(
                m, cdir, prior_kwargs, [1001], 64, domain_randomize=True,
                stress="none", record_traj=out_dir / f"traj_{m}.npz",
            )
            print(f"Saved traj_{m}.npz", flush=True)
        return

    def _eval_method_multi_seed(method: str, dr: bool, stress: str = "none"):
        if method in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf", "rh_vis_cbf"):
            res = eval_one_runner(method, None, prior_kwargs, args.test_seeds, args.num_envs, dr, stress)
            # Variability across test seeds
            rows = res["seed_rows"]
            summary = {
                k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
                for k in res
                if k != "seed_rows"
            }
            return {"method": method, "per_seed": rows, "summary": summary}
        else:
            per_train_seed = []
            for ts in args.train_seeds:
                cdir = args.ckpt_root / method / f"seed_{ts}"
                if not (cdir / "checkpoint.pt").exists():
                    print(f"WARNING: skipping missing {cdir}", flush=True)
                    continue
                res = eval_one_runner(method, cdir, prior_kwargs, args.test_seeds, args.num_envs, dr, stress)
                res["train_seed"] = ts
                per_train_seed.append(res)
            keys = [k for k in per_train_seed[0] if k not in ("seed_rows", "train_seed")] if per_train_seed else []
            summary = {
                k: {
                    "mean": float(np.mean([r[k] for r in per_train_seed])),
                    "std": float(np.std([r[k] for r in per_train_seed], ddof=1)) if len(per_train_seed) > 1 else 0.0,
                }
                for k in keys
            }
            return {"method": method, "n_seeds": len(per_train_seed), "per_train_seed": per_train_seed, "summary": summary}

    payload = {"suite": args.suite, "test_seeds": args.test_seeds, "num_envs": args.num_envs, "results": {}}

    if args.suite == "e2":
        methods = args.methods or ["cv_kf_pid", "imm_vis_cbf", "ppo_scratch", "bc_ppo", "residual_ppo", "bart"]
        for cond, dr in [("nominal", False), ("dr_occ", True)]:
            payload["results"][cond] = {}
            for m in methods:
                r = _eval_method_multi_seed(m, dr=dr, stress="none")
                payload["results"][cond][m] = r
                s = r["summary"]
                if not s:
                    continue
                print(
                    f"[E2 {cond:7s} | {m:12s}] succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                    f"vis={s['visible_fraction']['mean']*100:5.1f}% maxd={s['max_dropout_seconds']['mean']:4.2f}s "
                    f"err={s['track_error']['mean']:4.2f}m coll={s['collision_rate']['mean']*100:4.1f}% "
                    f"occ={s['occlusion_steps']['mean']:5.1f} fov={s['fov_loss_steps']['mean']:5.1f}",
                    flush=True,
                )

    elif args.suite == "e3":
        methods = args.methods or ["bart", "bart_no_imm", "bart_no_viscbf", "bart_no_unc", "imm_vis_cbf"]
        for m in methods:
            r = _eval_method_multi_seed(m, dr=True, stress="none")
            payload["results"][m] = r
            s = r["summary"]
            if not s:
                continue
            print(
                f"[E3 {m:14s}] succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                f"vis={s['visible_fraction']['mean']*100:5.1f}% coll={s['collision_rate']['mean']*100:4.1f}% "
                f"occ={s['occlusion_steps']['mean']:5.1f} fov={s['fov_loss_steps']['mean']:5.1f}",
                flush=True,
            )

    elif args.suite == "e4":
        methods = args.methods or ["cv_kf_pid", "imm_vis_cbf", "residual_ppo", "bart"]
        stresses = ["noise_030", "noise_045", "dryden_03", "dryden_06", "agile_15x"]
        for st in stresses:
            payload["results"][st] = {}
            for m in methods:
                r = _eval_method_multi_seed(m, dr=True, stress=st)
                payload["results"][st][m] = r
                s = r["summary"]
                if not s:
                    continue
                print(
                    f"[E4 {st:10s} | {m:12s}] succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                    f"vis={s['visible_fraction']['mean']*100:5.1f}% coll={s['collision_rate']['mean']*100:4.1f}%",
                    flush=True,
                )

    elif args.suite == "e5":
        methods = args.methods or ["cv_kf_pid", "imm_vis_cbf", "residual_ppo", "bart"]
        stresses = ["ood_9cyl", "ood_evasive"]
        for st in stresses:
            payload["results"][st] = {}
            for m in methods:
                r = _eval_method_multi_seed(m, dr=True, stress=st)
                payload["results"][st][m] = r
                s = r["summary"]
                if not s:
                    continue
                print(
                    f"[E5 {st:11s} | {m:12s}] succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                    f"vis={s['visible_fraction']['mean']*100:5.1f}% coll={s['collision_rate']['mean']*100:4.1f}%",
                    flush=True,
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Saved {args.suite} results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
