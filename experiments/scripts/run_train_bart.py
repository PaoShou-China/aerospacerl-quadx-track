"""Unified matched-budget trainer for QuadX-Track RL baselines & BART ablations.

Supported methods (--method):
  - ppo_scratch   : Memoryless PPO from scratch on 25-D obs
  - bc_ppo        : BC warm-started PPO on 25-D obs
  - residual_ppo  : Residual PPO over cv_kf_pid on 25-D obs
  - bart          : Full BART (M1 IMM-KF + M2 Vis-CBF prior + M3 Belief-Residual PPO)
  - bart_no_imm   : Ablation — replace IMM-KF with single-model CV-KF
  - bart_no_viscbf: Ablation — replace Vis-CBF active viewpoint prior with fixed-offset SE(3)
  - bart_no_unc   : Ablation — remove covariance/mode/dropout-age from policy input

All methods share the exact same QuadXTrackEnv dynamics, DR+Occlusion training
condition, interaction budget (num_envs x num_steps x updates), and PPO
hyperparameters.
"""

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
for _cand in [
    _HERE.parents[4] / "aerospace-rl-benchmark",
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]:
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from bart_core import BARTEnvWrapper  # noqa: E402
from algorithms.train_utils import run_training  # noqa: E402
from environments.multirotor import QuadXTrackEnv  # noqa: E402


# Default tuned prior params (overridden by --prior-json from E1 validation tuning)
DEFAULT_PRIOR = dict(
    z_clear=0.75,
    k_unc_z=0.90,
    r_safe=0.40,
    ref_alpha=0.35,
    vel_decay_lost=0.65,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "ppo_scratch",
            "bc_ppo",
            "residual_ppo",
            "bart",
            "bart_no_imm",
            "bart_rh",
            "bart_cv_v2",
            "bart_no_viscbf",
            "bart_no_unc",
        ],
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps-per-env", type=int, default=100)
    parser.add_argument("--alpha-res", type=float, default=0.35)
    parser.add_argument("--prior-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()

    prior_kwargs = dict(DEFAULT_PRIOR)
    if args.prior_json is not None and args.prior_json.exists():
        data = json.loads(args.prior_json.read_text())
        if "selected" in data:
            prior_kwargs.update(data["selected"])

    env_kwargs = {"domain_randomize": True}
    bc_warmstart = None
    env_wrapper = None

    if args.method == "ppo_scratch":
        pass
    elif args.method == "bc_ppo":
        bc_warmstart = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)
    elif args.method == "residual_ppo":
        env_kwargs["residual"] = True
    elif args.method == "bart":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=True,
            single_cv=False,
            include_uncertainty=True,
            prior_kwargs=prior_kwargs,
        )
    elif args.method == "bart_no_imm":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=True,
            single_cv=True,
            include_uncertainty=True,
            prior_kwargs=prior_kwargs,
        )
    elif args.method == "bart_rh":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=True,
            single_cv=True,
            include_uncertainty=True,
            receding_horizon=True,
            prior_kwargs=prior_kwargs,
        )
    elif args.method == "bart_cv_v2":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=True,
            single_cv=True,
            include_uncertainty=True,
            prior_kwargs=prior_kwargs,
            dp_scale=(3.5, 3.5, 2.5),
            vis_shaping=True,
        )
    elif args.method == "bart_no_viscbf":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=False,
            single_cv=False,
            include_uncertainty=True,
            prior_kwargs=prior_kwargs,
        )
    elif args.method == "bart_no_unc":
        env_wrapper = lambda e: BARTEnvWrapper(
            e,
            alpha_res=args.alpha_res,
            use_vis_cbf=True,
            single_cv=False,
            include_uncertainty=False,
            prior_kwargs=prior_kwargs,
        )

    t0 = time.perf_counter()
    run_training(
        task="quadx_track",
        env_cls=QuadXTrackEnv,
        num_envs=args.num_envs,
        updates=args.updates,
        seed=args.seed,
        backend=args.backend,
        resume=False,
        clean=True,
        out_dir=args.out_dir,
        algo="ppo",
        env_kwargs=env_kwargs,
        bc_warmstart=bc_warmstart,
        env_wrapper=env_wrapper,
        lr_schedule="fixed",
        learning_rate=3e-4,
        entropy_coef=0.01,
        init_std=1.0,
        num_steps_per_env=args.steps_per_env,
        num_learning_epochs=5,
        experiment_meta={
            "project_id": "QUADX-TRACK-TAES-2026",
            "method": args.method,
            "alpha_res": args.alpha_res,
            "prior_kwargs": prior_kwargs,
            "protocol_version": "v1.0",
        },
    )
    wall = time.perf_counter() - t0
    meta_file = args.out_dir / "bart_train_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "method": args.method,
                "seed": args.seed,
                "num_envs": args.num_envs,
                "updates": args.updates,
                "steps_per_env": args.steps_per_env,
                "transitions": args.num_envs * args.updates * args.steps_per_env,
                "alpha_res": args.alpha_res,
                "prior_kwargs": prior_kwargs,
                "wall_seconds": wall,
            },
            indent=2,
        )
    )
    print(f"DONE {args.method} seed={args.seed} in {wall:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
