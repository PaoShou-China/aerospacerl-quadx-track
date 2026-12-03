"""Automated Stage 3 runner for QUADX-TRACK-TAES-2026.

Runs matched-budget 5-seed training for all RL arms (with resume/skip for
already completed seeds), then executes the complete E2–E6 held-out evaluation
suite and representative trajectory export.

Can run locally on RTX 4060 (aerospace-rl conda env) or on remote desktop
RTX 3090 (genesislab conda env) via --worker {all, a, b}.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "experiments" / "scripts"
RES = ROOT / "experiments" / "results"
CKPTS = RES / "CKPTS"
PRIOR_JSON = RES / "E1_TUNING" / "imm_vis_cbf_tuning.json"

WORKER_A_METHODS = ["bart", "bart_no_imm", "bart_no_viscbf", "bart_no_unc"]
WORKER_B_METHODS = ["residual_ppo", "bc_ppo", "ppo_scratch"]


def run_cmd(cmd: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
        print(f"!!! FAILED ({proc.returncode}) after {dt:.1f}s:\n" + "\n".join(tail), flush=True)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    print(f"<<< OK in {dt:.1f}s (log: {log_path})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["all", "a", "b", "eval"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 21, 42, 77])
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--steps-per-env", type=int, default=100)
    parser.add_argument("--eval-envs", type=int, default=256)
    args = parser.parse_args()

    py = sys.executable

    if args.worker in ("all", "a", "b"):
        methods = (
            WORKER_A_METHODS + WORKER_B_METHODS
            if args.worker == "all"
            else (WORKER_A_METHODS if args.worker == "a" else WORKER_B_METHODS)
        )
        for m in methods:
            for s in args.seeds:
                out_dir = CKPTS / m / f"seed_{s}"
                if (out_dir / "checkpoint.pt").exists() and (out_dir / "bart_train_meta.json").exists():
                    print(f"SKIP completed {m} seed={s}", flush=True)
                    continue
                cmd = [
                    py,
                    str(SCRIPTS / "run_train_bart.py"),
                    "--method", m,
                    "--seed", str(s),
                    "--num-envs", str(args.num_envs),
                    "--updates", str(args.updates),
                    "--steps-per-env", str(args.steps_per_env),
                    "--prior-json", str(PRIOR_JSON),
                    "--out-dir", str(out_dir),
                ]
                run_cmd(cmd, out_dir / "train_stdout.log")

    if args.worker in ("all", "eval"):
        seed_args = [str(s) for s in args.seeds]
        for suite, out_rel in [
            ("e2", RES / "E2_MAIN" / "e2_results.json"),
            ("e3", RES / "E3_ABLATION" / "e3_results.json"),
            ("e4", RES / "E4_ROBUST" / "e4_results.json"),
            ("e5", RES / "E5_OOD" / "e5_results.json"),
            ("e6", RES / "E6_LATENCY" / "e6_latency.json"),
            ("traj", RES / "TRAJ"),
        ]:
            cmd = [
                py,
                str(SCRIPTS / "run_eval_suite.py"),
                "--suite", suite,
                "--ckpt-root", str(CKPTS),
                "--prior-json", str(PRIOR_JSON),
                "--train-seeds", *seed_args,
                "--num-envs", str(args.eval_envs),
                "--out", str(out_rel),
            ]
            log_file = RES / f"eval_{suite}.log"
            run_cmd(cmd, log_file)

    print("\n=== STAGE 3 PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
