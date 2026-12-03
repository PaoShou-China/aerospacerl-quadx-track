"""Stage 1 diagnostic evaluation of QuadXTrackEnv baselines (cv_kf_pid).

Reuses one QuadXTrackEnv per condition (nominal vs dr_occ) and breaks down
visible_fraction, lost_seconds, max_dropout_seconds, track_error, collisions
(cylinder vs ground), and loss causes (fov_loss, range_loss, occlusion_steps)
in a single pass.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
for _cand in [
    _HERE.parents[4] / "aerospace-rl-benchmark",
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]:
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from environments.common.plant import TensorRandom  # noqa: E402
from environments.multirotor import QuadXTrackEnv  # noqa: E402
from environments.multirotor.track_env import _cylinder_collision  # noqa: E402
from algorithms.baselines.baselines import QuadXTrackKFBaseline  # noqa: E402


def run_condition(seeds, num_envs: int, domain_randomize: bool, backend: str):
    cond = "dr_occ" if domain_randomize else "nominal"
    env = QuadXTrackEnv(
        num_envs=num_envs,
        backend=backend,
        seed=seeds[0],
        domain_randomize=domain_randomize,
    )
    ctrl = QuadXTrackKFBaseline(env)

    # Hook _control_step once to separate cylinder vs ground collisions
    counters = {"cyl": 0, "gnd": 0}
    orig_control_step = env._control_step

    def _wrapped_control_step(restore):
        active_before = ~(env.terminated | env.truncated)
        orig_control_step(restore)
        newly_term = env.terminated & active_before
        if bool(newly_term.any()):
            p = env.plant.state()[0]
            counters["cyl"] += int((_cylinder_collision(p) & newly_term).sum().item())
            counters["gnd"] += int((env.plant.ground_contact & newly_term).sum().item())

    env._control_step = _wrapped_control_step

    rows = []
    for s in seeds:
        torch.manual_seed(s)
        env._seed = s
        env._dr_counter = 0
        env.plant.rng = TensorRandom(num_envs, env.device, s)
        env.sensor_rng = TensorRandom(num_envs, env.device, s + 7919)
        env.reset()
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
                actions = ctrl.actions(obs)
                obs, _, term, trunc, _ = env.step(actions)
                ctrl.reset_idx(term | trunc)
                steps += 1
                if float(env.completed_episodes.sum().item()) - ep0 >= num_envs:
                    break
        wall = time.perf_counter() - t0

        episodes = float(env.completed_episodes.sum().item()) - ep0
        successes = float(env.completed_successes.sum().item()) - suc0
        mean_ret = (float(env.completed_returns.sum().item()) - ret0) / max(episodes, 1.0)
        m = {
            k: float((v - m0[k]).item()) / max(episodes, 1.0)
            for k, v in env.completed_metrics.items()
        }
        cyl_hits = counters["cyl"] - cyl0
        gnd_hits = counters["gnd"] - gnd0
        tot_loss = m["fov_loss_steps"] + m["range_loss_steps"] + m["occlusion_steps"]
        fov_sh = m["fov_loss_steps"] / tot_loss if tot_loss > 0 else 0.0
        rng_sh = m["range_loss_steps"] / tot_loss if tot_loss > 0 else 0.0
        occ_sh = m["occlusion_steps"] / tot_loss if tot_loss > 0 else 0.0

        row = {
            "method": "cv_kf_pid",
            "condition": cond,
            "seed": s,
            "num_envs": num_envs,
            "episodes": int(episodes),
            "success_rate": successes / max(episodes, 1.0),
            "mean_return": mean_ret,
            "visible_fraction": m["visible_fraction"],
            "lost_seconds": m["lost_seconds"],
            "max_dropout_seconds": m["max_dropout_seconds"],
            "track_error": m["track_error"],
            "flight_distance": m["flight_distance"],
            "collision_rate": m["collisions"],
            "cyl_collision_rate": cyl_hits / max(episodes, 1.0),
            "gnd_collision_rate": gnd_hits / max(episodes, 1.0),
            "oob_rate": m["out_of_bounds"],
            "timeout_fail_rate": m["timeouts"],
            "fov_loss_steps": m["fov_loss_steps"],
            "range_loss_steps": m["range_loss_steps"],
            "occlusion_steps": m["occlusion_steps"],
            "fov_loss_share": fov_sh,
            "range_loss_share": rng_sh,
            "occlusion_share": occ_sh,
            "wall_seconds": wall,
        }
        rows.append(row)
        print(
            f"[{cond:7s} | seed={s:3d}] "
            f"succ={row['success_rate']*100:5.1f}%  "
            f"vis={row['visible_fraction']*100:5.1f}%  "
            f"lost={row['lost_seconds']:4.2f}s  "
            f"max_drop={row['max_dropout_seconds']:4.2f}s  "
            f"err={row['track_error']:4.2f}m  "
            f"coll={row['collision_rate']*100:4.1f}% "
            f"(cyl={row['cyl_collision_rate']*100:4.1f}%, gnd={row['gnd_collision_rate']*100:4.1f}%)  "
            f"loss(fov/rng/occ)="
            f"{row['fov_loss_steps']:5.1f}/{row['range_loss_steps']:4.1f}/{row['occlusion_steps']:5.1f} "
            f"({fov_sh*100:4.1f}%/{rng_sh*100:4.1f}%/{occ_sh*100:4.1f}%)  "
            f"[{wall:.1f}s]",
            flush=True,
        )

    env.close()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 21])
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for dr in [False, True]:
        results.extend(run_condition(args.seeds, args.num_envs, dr, args.backend))

    summary = {}
    for cond in ["nominal", "dr_occ"]:
        sub = [r for r in results if r["condition"] == cond]
        keys = [
            "success_rate", "visible_fraction", "lost_seconds", "max_dropout_seconds",
            "track_error", "collision_rate", "cyl_collision_rate", "gnd_collision_rate",
            "timeout_fail_rate", "fov_loss_steps", "range_loss_steps", "occlusion_steps",
            "fov_loss_share", "range_loss_share", "occlusion_share",
        ]
        summary[cond] = {
            k: {
                "mean": sum(r[k] for r in sub) / len(sub),
                "std": (
                    sum((r[k] - sum(x[k] for x in sub) / len(sub)) ** 2 for r in sub)
                    / max(len(sub) - 1, 1)
                ) ** 0.5,
            }
            for k in keys
        }

    args.out.write_text(json.dumps({"results": results, "summary": summary}, indent=2))
    print(f"\nSaved diagnostics to {args.out}", flush=True)


if __name__ == "__main__":
    main()
