"""Merge local (BART variants) and remote (5 baselines) evaluation JSONs for E2, E4, E5
and compute Welch's two-sided t-test p-values across seeds for Table I and text claims.
"""

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "experiments" / "results"


def _welch_t_pvalue(x, y):
    """Two-sided Welch's t-test p-value using normal/Student-t approximation (or scipy if present)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or len(y) < 2:
        return None
    try:
        from scipy import stats
        res = stats.ttest_ind(x, y, equal_var=False)
        return float(res.pvalue)
    except Exception:
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        se = math.sqrt(vx / len(x) + vy / len(y) + 1e-18)
        t = abs(mx - my) / se
        # Two-sided normal approx fallback
        return float(math.erfc(t / math.sqrt(2.0)))


def merge_suite(base_path: Path, bart_path: Path, out_path: Path, extra_paths=()):
    if not base_path.exists() or not bart_path.exists():
        print(f"[SKIP] Missing input for {out_path.name}: base={base_path.exists()}, bart={bart_path.exists()}")
        return None
    base = json.loads(base_path.read_text(encoding="utf-8-sig"))
    bart = json.loads(bart_path.read_text(encoding="utf-8-sig"))
    extras = [json.loads(p.read_text(encoding="utf-8-sig")) for p in extra_paths if p.exists()]
    merged = dict(base)
    merged["results"] = {}
    all_conds = list(base["results"].keys())
    for src in [bart] + extras:
        for c in src["results"]:
            if c not in all_conds:
                all_conds.append(c)
    for cond in all_conds:
        merged["results"][cond] = {}
        if cond in base["results"]:
            merged["results"][cond].update(base["results"][cond])
        for src in extras:
            if cond in src["results"]:
                merged["results"][cond].update(src["results"][cond])
        if cond in bart["results"]:
            merged["results"][cond].update(bart["results"][cond])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[OK] Merged -> {out_path}")
    return merged


def print_e2_summary(e2):
    print("\n================ E2 MAIN COMPARISON ================")
    for cond in ["nominal", "dr_occ"]:
        if cond not in e2["results"]:
            continue
        print(f"\n--- {cond.upper()} ---")
        sub = e2["results"][cond]
        for m, data in sub.items():
            s = data["summary"]
            print(
                f"  {m:15s} | succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                f"| vis={s['visible_fraction']['mean']*100:5.1f}±{s['visible_fraction']['std']*100:4.1f}% "
                f"| maxD={s['max_dropout_seconds']['mean']:.2f}±{s['max_dropout_seconds']['std']:.2f}s "
                f"| err={s['track_error']['mean']:.2f}±{s['track_error']['std']:.2f}m "
                f"| coll={s['collision_rate']['mean']*100:4.1f}±{s['collision_rate']['std']*100:3.1f}% "
                f"| occ/fov={s['occlusion_steps']['mean']:.1f}/{s['fov_loss_steps']['mean']:.1f}"
            )
        # Welch t-tests of bart_no_imm (BART-CV) and bart (BART-IMM) vs baselines
        for hero in ["bart_no_imm", "bart"]:
            if hero not in sub:
                continue
            h_rows = sub[hero].get("per_train_seed") or sub[hero].get("per_test_seed") or []
            h_sr = [r["success_rate"] for r in h_rows]
            print(f"  Welch p-values ({hero} vs others, success_rate):")
            for m, data in sub.items():
                if m == hero:
                    continue
                m_rows = data.get("per_train_seed") or data.get("per_test_seed") or []
                m_sr = [r["success_rate"] for r in m_rows]
                p = _welch_t_pvalue(h_sr, m_sr)
                print(f"    vs {m:15s}: p = {p:.4g}" if p is not None else f"    vs {m:15s}: N/A")


def print_stress_summary(label, data):
    print(f"\n================ {label} ================")
    for cond, sub in data["results"].items():
        print(f"\n--- {cond} ---")
        for m, d in sub.items():
            s = d["summary"]
            print(
                f"  {m:15s} | succ={s['success_rate']['mean']*100:5.1f}±{s['success_rate']['std']*100:4.1f}% "
                f"| vis={s['visible_fraction']['mean']*100:5.1f}% "
                f"| coll={s['collision_rate']['mean']*100:4.1f}% "
                f"| occ/fov={s['occlusion_steps']['mean']:.1f}/{s['fov_loss_steps']['mean']:.1f}"
            )


if __name__ == "__main__":
    e2 = merge_suite(
        RES_DIR / "E2_MAIN" / "e2_baselines.json",
        RES_DIR / "E2_MAIN" / "e2_bart.json",
        RES_DIR / "E2_MAIN" / "e2_results.json",
        extra_paths=[RES_DIR / "E2_MAIN" / "e2_cv_vis_cbf.json"],
    )
    e4 = merge_suite(
        RES_DIR / "E4_ROBUST" / "e4_baselines.json",
        RES_DIR / "E4_ROBUST" / "e4_bart.json",
        RES_DIR / "E4_ROBUST" / "e4_results.json",
        extra_paths=[RES_DIR / "E4_ROBUST" / "e4_cv_vis_cbf.json"],
    )
    e5 = merge_suite(
        RES_DIR / "E5_OOD" / "e5_baselines.json",
        RES_DIR / "E5_OOD" / "e5_bart.json",
        RES_DIR / "E5_OOD" / "e5_results.json",
        extra_paths=[RES_DIR / "E5_OOD" / "e5_cv_vis_cbf.json"],
    )
    # Also attach cv_vis_cbf DR+Occ into e3_results.json for unconfounded E3 ablation panel
    e3_path = RES_DIR / "E3_ABLATION" / "e3_results.json"
    if e3_path.exists() and e2 and "cv_vis_cbf" in e2["results"]["dr_occ"]:
        e3 = json.loads(e3_path.read_text(encoding="utf-8-sig"))
        e3["results"]["cv_vis_cbf"] = e2["results"]["dr_occ"]["cv_vis_cbf"]
        e3_path.write_text(json.dumps(e3, indent=2), encoding="utf-8")
        print(f"[OK] Added cv_vis_cbf to {e3_path}")
    if e2:
        print_e2_summary(e2)
    if e4:
        print_stress_summary("E4 ROBUSTNESS", e4)
    if e5:
        print_stress_summary("E5 OOD", e5)
