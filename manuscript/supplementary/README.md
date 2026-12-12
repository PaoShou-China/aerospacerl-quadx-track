# Supplementary Material — QUADX-TRACK-TAES-2026

This directory accompanies the IEEE TAES manuscript *"Belief-Aware Active Target Tracking for Micro-Quadrotors Under Occlusions and Partial Observability"* (Method: **BART**).

## Contents & Reproduction Links
- **Upstream Benchmark (Unmodified):** `https://github.com/PaoShou-China/aerospace-rl-benchmark` (branch `main`, commit `165388cbb51d6339e2d4b8523c56257a37332375`), task `environments/multirotor/track_env.py`.
- **Method & Baselines Source:** `papers/quadx_track/experiments/scripts/bart_core.py`, `run_train_bart.py`, `run_eval_suite.py`, `tune_imm_vis_cbf.py`, `test_bart_unit.py`.
- **Analysis & Vector Plotting Scripts:** `papers/quadx_track/experiments/analysis/make_schematic_figures.py`, `make_experiment_figures.py`.
- **Raw Experimental Artifacts:** Stored under `papers/quadx_track/experiments/results/` (`DIAG-001/`, `E1_TUNING/`, `E2_MAIN/`, `E3_ABLATION/`, `E4_ROBUST/`, `E5_OOD/`, `E6_LATENCY/`, `TRAJ/`) and indexed in `papers/quadx_track/research/RESULTS_LEDGER.md`.
