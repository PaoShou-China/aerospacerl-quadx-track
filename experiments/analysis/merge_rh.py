"""Merge 5-seed BART-RH (3s + 2s) and RH-Vis-CBF into unified E2/E3/E4/E5 JSONs."""

import json
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path("papers/quadx_track/experiments/results")
KEYS = [
    "success_rate", "visible_fraction", "lost_seconds", "max_dropout_seconds",
    "track_error", "collision_rate", "cyl_collision_rate", "gnd_collision_rate",
    "fov_loss_steps", "range_loss_steps", "occlusion_steps", "control_effort",
]


def combine_bart_rh_5seed():
    d3 = json.loads((RES / "E2_MAIN/e2_bart_rh_3s.json").read_text(encoding="utf-8-sig"))
    d2 = json.loads((RES / "E2_MAIN/e2_bart_rh_2s.json").read_text(encoding="utf-8-sig"))
    out = dict(d3)
    out["results"] = {}
    for cond in ["nominal", "dr_occ"]:
        pts = d3["results"][cond]["bart_rh"]["per_train_seed"] + d2["results"][cond]["bart_rh"]["per_train_seed"]
        summ = {
            k: {"mean": float(np.mean([r[k] for r in pts])), "std": float(np.std([r[k] for r in pts], ddof=1))}
            for k in KEYS if k in pts[0]
        }
        out["results"][cond] = {"bart_rh": {"method": "bart_rh", "n_seeds": len(pts), "per_train_seed": pts, "summary": summ}}
        print(
            f"5-seed BART-RH {cond:7s}: succ={summ['success_rate']['mean']*100:.1f}±{summ['success_rate']['std']*100:.1f}% "
            f"vis={summ['visible_fraction']['mean']*100:.1f}% maxD={summ['max_dropout_seconds']['mean']:.2f}s "
            f"err={summ['track_error']['mean']:.2f}m coll={summ['collision_rate']['mean']*100:.2f}% "
            f"occ/fov={summ['occlusion_steps']['mean']:.1f}/{summ['fov_loss_steps']['mean']:.1f}"
        )
    (RES / "E2_MAIN/e2_bart_rh.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def merge_all():
    combine_bart_rh_5seed()
    for suite, rel, extras in [
        ("E2_MAIN", "e2_results.json", ["E2_MAIN/e2_rh_vis_cbf.json", "E2_MAIN/e2_bart_rh.json"]),
        ("E4_ROBUST", "e4_results.json", ["E4_ROBUST/e4_rh_vis_cbf.json", "E4_ROBUST/e4_bart_rh.json"]),
        ("E5_OOD", "e5_results.json", ["E5_OOD/e5_rh_vis_cbf.json", "E5_OOD/e5_bart_rh.json"]),
    ]:
        base = json.loads((RES / suite / rel).read_text(encoding="utf-8-sig"))
        for ep in extras:
            ex = json.loads((RES / ep).read_text(encoding="utf-8-sig"))
            for c, sub in ex["results"].items():
                base["results"].setdefault(c, {}).update(sub)
        (RES / suite / rel).write_text(json.dumps(base, indent=2), encoding="utf-8")

    e3 = json.loads((RES / "E3_ABLATION/e3_results.json").read_text(encoding="utf-8-sig"))
    e2 = json.loads((RES / "E2_MAIN/e2_results.json").read_text(encoding="utf-8-sig"))
    e3["results"]["rh_vis_cbf"] = e2["results"]["dr_occ"]["rh_vis_cbf"]
    e3["results"]["bart_rh"] = e2["results"]["dr_occ"]["bart_rh"]
    (RES / "E3_ABLATION/e3_results.json").write_text(json.dumps(e3, indent=2), encoding="utf-8")

    # Welch t-tests of bart_rh vs all RL baselines on E2 DR+Occ & Nominal
    for cond in ["nominal", "dr_occ"]:
        sub = e2["results"][cond]
        h = [r["success_rate"] for r in sub["bart_rh"]["per_train_seed"]]
        print(f"\nWelch p-values (bart_rh vs RL baselines, {cond}):")
        for m in ["ppo_scratch", "bc_ppo", "residual_ppo", "bart", "bart_no_imm"]:
            o = [r["success_rate"] for r in sub[m]["per_train_seed"]]
            p = stats.ttest_ind(h, o, equal_var=False).pvalue
            print(f"  vs {m:14s}: p = {p:.4g}")


if __name__ == "__main__":
    merge_all()
