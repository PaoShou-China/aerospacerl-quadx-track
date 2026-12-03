"""E1 Validation Tuning for Strong Classical Baseline: imm_vis_cbf.

Tunes key visibility/CBF/altitude parameters on independent validation seed 101
(256 envs, DR + Occlusion) — NEVER using test seeds {1001, 1002, 1003}.
Saves results to experiments/results/E1_TUNING/imm_vis_cbf_tuning.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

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

from bart_core import IMMVisCBFController  # noqa: E402
from environments.common.plant import TensorRandom  # noqa: E402
from environments.multirotor import QuadXTrackEnv  # noqa: E402
from environments.multirotor.track_env import _cylinder_collision  # noqa: E402


# Compact, physically interpretable tuning grid on independent validation seed 101
GRID = [
    # (z_clear, k_unc_z, r_safe, ref_alpha, vel_decay_lost)
    (0.50, 0.70, 0.35, 0.35, 0.65),
    (0.75, 0.90, 0.40, 0.35, 0.65),
    (0.75, 1.20, 0.40, 0.45, 0.50),
    (1.00, 1.00, 0.45, 0.40, 0.50),
    (1.00, 1.40, 0.45, 0.50, 0.40),
    (0.60, 0.00, 0.35, 0.35, 0.80),
]


def eval_combo(env, counters, seed: int, num_envs: int, params):
    z_clear, k_unc_z, r_safe, ref_alpha, vel_decay = params
    torch.manual_seed(seed)
    env._seed = seed
    env._dr_counter = 0
    env.plant.rng = TensorRandom(num_envs, env.device, seed)
    env.sensor_rng = TensorRandom(num_envs, env.device, seed + 7919)
    env.reset()

    ctrl = IMMVisCBFController(
        env,
        z_clear=z_clear,
        k_unc_z=k_unc_z,
        r_safe=r_safe,
        ref_alpha=ref_alpha,
        vel_decay_lost=vel_decay,
    )
    ctrl.reset_idx(torch.ones(num_envs, device=env.device, dtype=torch.bool))
    obs = env.get_observations()

    ep0 = float(env.completed_episodes.sum().item())
    suc0 = float(env.completed_successes.sum().item())
    ret0 = float(env.completed_returns.sum().item())
    m0 = {k: v.clone() for k, v in env.completed_metrics.items()}
    cyl0, gnd0 = counters["cyl"], counters["gnd"]

    t0 = time.perf_counter()
    steps = 0
    with torch.no_grad():
        while steps < 1300:
            act = ctrl.actions(obs)
            obs, _, term, trunc, _ = env.step(act)
            ctrl.reset_idx(term | trunc)
            steps += 1
            if float(env.completed_episodes.sum().item()) - ep0 >= num_envs:
                break
    wall = time.perf_counter() - t0

    eps = float(env.completed_episodes.sum().item()) - ep0
    succ = float(env.completed_successes.sum().item()) - suc0
    mean_ret = (float(env.completed_returns.sum().item()) - ret0) / max(eps, 1.0)
    m = {k: float((v - m0[k]).item()) / max(eps, 1.0) for k, v in env.completed_metrics.items()}
    cyl_r = (counters["cyl"] - cyl0) / max(eps, 1.0)
    gnd_r = (counters["gnd"] - gnd0) / max(eps, 1.0)

    sr = succ / max(eps, 1.0)
    score = sr + 0.5 * m["visible_fraction"] - 0.15 * m["track_error"] - 2.0 * m["collisions"]
    return {
        "z_clear": z_clear,
        "k_unc_z": k_unc_z,
        "r_safe": r_safe,
        "ref_alpha": ref_alpha,
        "vel_decay_lost": vel_decay,
        "success_rate": sr,
        "mean_return": mean_ret,
        "visible_fraction": m["visible_fraction"],
        "lost_seconds": m["lost_seconds"],
        "max_dropout_seconds": m["max_dropout_seconds"],
        "track_error": m["track_error"],
        "collision_rate": m["collisions"],
        "cyl_collision_rate": cyl_r,
        "gnd_collision_rate": gnd_r,
        "fov_loss_steps": m["fov_loss_steps"],
        "range_loss_steps": m["range_loss_steps"],
        "occlusion_steps": m["occlusion_steps"],
        "score": score,
        "wall_seconds": wall,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = QuadXTrackEnv(num_envs=args.num_envs, backend=args.backend, seed=args.seed, domain_randomize=True)

    counters = {"cyl": 0, "gnd": 0}
    orig_cs = env._control_step

    def _wrapped_cs(restore):
        active_before = ~(env.terminated | env.truncated)
        orig_cs(restore)
        newly_term = env.terminated & active_before
        if bool(newly_term.any()):
            p = env.plant.state()[0]
            counters["cyl"] += int((_cylinder_collision(p) & newly_term).sum().item())
            counters["gnd"] += int((env.plant.ground_contact & newly_term).sum().item())

    env._control_step = _wrapped_cs

    rows = []
    for i, params in enumerate(GRID):
        row = eval_combo(env, counters, args.seed, args.num_envs, params)
        rows.append(row)
        print(
            f"[combo {i}] zc={row['z_clear']:.2f} ku={row['k_unc_z']:.2f} rs={row['r_safe']:.2f} "
            f"ra={row['ref_alpha']:.2f} vd={row['vel_decay_lost']:.2f} | "
            f"succ={row['success_rate']*100:5.1f}% vis={row['visible_fraction']*100:5.1f}% "
            f"lost={row['lost_seconds']:4.2f}s maxd={row['max_dropout_seconds']:4.2f}s "
            f"err={row['track_error']:4.2f}m coll={row['collision_rate']*100:4.1f}% "
            f"(cyl={row['cyl_collision_rate']*100:4.1f}%) occ={row['occlusion_steps']:4.1f} "
            f"fov={row['fov_loss_steps']:4.1f} score={row['score']:.3f} [{row['wall_seconds']:.1f}s]",
            flush=True,
        )

    best = max(rows, key=lambda r: (r["score"], r["success_rate"], -r["collision_rate"]))
    selected = {k: best[k] for k in ("z_clear", "k_unc_z", "r_safe", "ref_alpha", "vel_decay_lost")}
    report = {
        "task": "quadx_track",
        "method": "imm_vis_cbf",
        "validation_seed": args.seed,
        "num_envs": args.num_envs,
        "domain_randomize": True,
        "selected": selected,
        "best_row": best,
        "rows": rows,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print("\nSELECTED imm_vis_cbf:", json.dumps(selected), flush=True)
    env.close()


if __name__ == "__main__":
    main()
