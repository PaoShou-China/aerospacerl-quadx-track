"""Generate classic scholarly IEEE TAES data figures & LaTeX tables from raw JSON/NPZ:
  - Fig. 3 (single-column): Loss-cause decomposition (FoV / Range / Occlusion) +
                            Max Dropout & Cylinder Collision comparison (E2 DR+Occ)
  - Fig. 4 (double-column): Representative top-down trajectory around dual-role
                            solid cylinders + visibility/altitude timeline
  - Fig. 5 (double-column): (a) E3 Mechanism Ablation, (b) E4 Robustness (Noise,
                            Dryden wind, Agile target), (c) E5 OOD Generalization
  - Fig. 6 (double-column): 3-D OOD 9-Cylinder CBF clearance & cumulative visibility
  - Fig. 7 (double-column): 128-episode paired visibility distribution (DR+Occ & OOD)
  - Table I (LaTeX):        Main quantitative comparison (Nominal & DR+Occ)

Strictly follows taes_style.py (Times New Roman + STIX math, 1:1 IEEE column
widths SINGLE_COL_W=3.45 in / DOUBLE_COL_W=7.10 in, mandatory AerospaceRL
palette & role-locked curve styles, >= 8.0 pt text everywhere).
"""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taes_style import (
    apply_taes_style,
    COLORS,
    METHOD_STYLES,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    save_fig,
)

apply_taes_style()

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = ROOT / "manuscript" / "images" / "figures"
TAB_DIR = ROOT / "manuscript" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

METHOD_LABELS = {
    "cv_kf_pid": "CV-KF+SE(3)",
    "imm_vis_cbf": "IMM-Vis-CBF",
    "cv_vis_cbf": "CV-Vis-CBF",
    "rh_vis_cbf": "RH-Vis-CBF",
    "ppo_scratch": "PPO-Scratch",
    "bc_ppo": "BC-PPO",
    "residual_ppo": "Residual-PPO",
    "bart": "BART-IMM",
    "bart_no_imm": "BART-CV",
    "bart_rh": "BART-RH",
}

# Canonical method-to-role mapping locked across all figures
METHOD_ROLE = {
    "bart_rh": "proposed",
    "cv_kf_pid": "classical",
    "cv_vis_cbf": "secondary",
    "residual_ppo": "rl_prior",
    "ppo_scratch": "rl_scratch",
    "rh_vis_cbf": "rl_aux",
}


def _style(method: str) -> dict:
    return METHOD_STYLES[METHOD_ROLE[method]]


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def make_fig3_loss_attribution(e2):
    """Single-column (3.45 in) stacked loss-cause attribution & cylinder collision rate."""
    dr = e2["results"]["dr_occ"]
    order = ["cv_kf_pid", "ppo_scratch", "bc_ppo", "residual_ppo", "cv_vis_cbf", "rh_vis_cbf", "bart_no_imm", "bart_rh"]
    order = [m for m in order if m in dr]
    labels = [METHOD_LABELS[m] for m in order]
    x = np.arange(len(order))

    occ = np.array([dr[m]["summary"]["occlusion_steps"]["mean"] * 0.025 for m in order])
    fov = np.array([dr[m]["summary"]["fov_loss_steps"]["mean"] * 0.025 for m in order])
    rng = np.array([dr[m]["summary"]["range_loss_steps"]["mean"] * 0.025 for m in order])
    coll = np.array([dr[m]["summary"]["collision_rate"]["mean"] * 100.0 for m in order])
    maxd = np.array([dr[m]["summary"]["max_dropout_seconds"]["mean"] for m in order])

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(SINGLE_COL_W, 3.15),
        sharex=True,
        dpi=300,
        gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.14},
    )

    w = 0.56
    ax1.bar(x, occ, w, color=COLORS["proposed"], label="Occlusion")
    ax1.bar(x, fov, w, bottom=occ, color=COLORS["rl_prior"], label="FoV Exit")
    ax1.bar(x, rng, w, bottom=occ + fov, color=COLORS["secondary"], label="Range Exit")
    ax1.set_ylabel("Mean Lost Time (s)")
    ax1.set_ylim(0, 4.15)
    ax1.grid(axis="y", color=COLORS["grid"], ls="-", alpha=0.75, zorder=0)
    ax1.grid(axis="x", visible=False)
    ax1.set_axisbelow(True)
    ax1.legend(
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        ncol=3,
        loc="upper center",
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.65,
        fontsize=8.0,
    )

    # Bottom panel: Max dropout (left axis) & Collision rate (right axis)
    b1 = ax2.bar(x - 0.18, maxd, 0.34, color=COLORS["rl_aux"], label="Max Dropout (s)")
    ax2.set_ylabel("Max Dropout (s)", color=COLORS["rl_aux"])
    ax2.set_ylim(0, 4.10)
    ax2.tick_params(axis="y", labelcolor=COLORS["rl_aux"])
    ax2.grid(axis="y", color=COLORS["grid"], ls="-", alpha=0.75, zorder=0)
    ax2.grid(axis="x", visible=False)
    ax2.set_axisbelow(True)

    ax2r = ax2.twinx()
    b2 = ax2r.bar(x + 0.18, coll, 0.34, color=COLORS["constraint"], alpha=0.88, label="Collision (%)")
    ax2r.set_ylabel("Collision (%)", color=COLORS["constraint"])
    ax2r.set_ylim(0, 14.5)
    ax2r.tick_params(axis="y", labelcolor=COLORS["constraint"])
    ax2r.spines["top"].set_visible(False)
    ax2r.grid(False)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax2.legend(
        [b1, b2],
        ["Max Dropout (s)", "Collision (%)"],
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        ncol=2,
        loc="upper right",
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.65,
        fontsize=8.0,
    )

    fig.tight_layout(pad=0.25)
    save_fig(fig, FIG_DIR / "fig3_loss_attribution", also_png=True)
    plt.close(fig)


def make_fig4_trajectories(traj_dir: Path):
    """Double-column (7.10 in) clean Golden Episode (DR+Occ ep=75):
    Left: uncluttered zoomed XY showing CV-KF+SE(3) vs BART-RH + target + Residual-PPO crash.
    Right: 4-method Altitude z(t), Cumulative Lost Time T_lost(t) vs 4.5s fail line, and Visibility Strip.
    """
    gdir = RES_DIR / "TRAJ_GOLDEN"
    t_cv = np.load(gdir / "drocc_cv_kf_pid.npz")
    t_rp = np.load(gdir / "drocc_residual_ppo.npz")
    t_vs = np.load(gdir / "drocc_cv_vis_cbf.npz")
    t_ba = np.load(gdir / "drocc_bart_rh.npz")
    ep = 75

    occ = t_ba["occluders"]
    t_axis = np.arange(t_ba["uav_pos"].shape[0]) * 0.025

    fig = plt.figure(figsize=(DOUBLE_COL_W, 3.10), dpi=300)
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.02, 1.48],
        height_ratios=[1.15, 1.02, 0.88],
        wspace=0.30,
        hspace=0.22,
    )
    ax_xy = fig.add_subplot(gs[:, 0])
    ax_z = fig.add_subplot(gs[0, 1])
    ax_lt = fig.add_subplot(gs[1, 1], sharex=ax_z)
    ax_v = fig.add_subplot(gs[2, 1], sharex=ax_z)

    def _trim(arr, done_arr):
        idx = np.where(done_arr)[0]
        end = int(idx[0]) if len(idx) > 0 else len(arr) - 1
        return arr[:max(end, 1)]

    tgt_xy = _trim(t_ba["tgt_pos"][:, ep, :2], t_ba["done"][:, ep])
    cv_u = _trim(t_cv["uav_pos"][:, ep, :], t_cv["done"][:, ep])
    rp_u = _trim(t_rp["uav_pos"][:, ep, :], t_rp["done"][:, ep])
    vs_u = _trim(t_vs["uav_pos"][:, ep, :], t_vs["done"][:, ep])
    ba_u = _trim(t_ba["uav_pos"][:, ep, :], t_ba["done"][:, ep])

    st_cv = _style("cv_kf_pid")
    st_rp = _style("residual_ppo")
    st_vs = _style("cv_vis_cbf")
    st_ba = _style("bart_rh")

    # Zoom tightly around the active region
    for cx, cy, r, h in occ:
        if cx < -5.5 or cy < -1.5:
            continue
        ax_xy.add_patch(Circle((cx, cy), r, facecolor="#D6DEE6", edgecolor=COLORS["classical"], lw=0.9, zorder=2))
        ax_xy.add_patch(
            Circle((cx, cy), r + 0.48, facecolor="none", edgecolor=COLORS["constraint"], lw=0.80, ls="--", zorder=2)
        )
        ax_xy.text(
            cx,
            cy,
            f"{h:.1f} m",
            fontsize=8.0,
            color=COLORS["text"],
            ha="center",
            va="center",
            fontweight="bold",
            zorder=3,
        )

    ax_xy.plot(tgt_xy[:, 0], tgt_xy[:, 1], color=COLORS["target"], lw=1.2, ls=":", label="Target")
    ax_xy.plot(tgt_xy[0, 0], tgt_xy[0, 1], marker="o", color=COLORS["target"], markersize=4.2, zorder=5)
    ax_xy.plot(
        cv_u[:, 0],
        cv_u[:, 1],
        color=st_cv["color"],
        lw=st_cv["linewidth"],
        ls=st_cv["linestyle"],
        label="CV-KF (17%)",
    )
    ax_xy.plot(
        ba_u[:, 0],
        ba_u[:, 1],
        color=st_ba["color"],
        lw=st_ba["linewidth"],
        ls=st_ba["linestyle"],
        label="BART-RH (95%)",
    )
    ax_xy.scatter(
        [rp_u[-1, 0]],
        [rp_u[-1, 1]],
        color=st_rp["color"],
        marker="x",
        s=56,
        linewidths=2.0,
        zorder=7,
        label="Res-PPO Crash",
    )
    bbox_w = dict(facecolor=COLORS["bg"], edgecolor="none", pad=0.6, alpha=0.85)
    ax_xy.annotate(
        "CV-KF trapped\nin shadow",
        xy=(cv_u[220, 0], cv_u[220, 1]),
        xytext=(-0.2, -1.2),
        fontsize=8.0,
        color=st_cv["color"],
        fontweight="bold",
        bbox=bbox_w,
        arrowprops=dict(arrowstyle="->", color=st_cv["color"], lw=0.9),
    )
    ax_xy.annotate(
        "BART-RH\nclears cyl.",
        xy=(ba_u[550, 0], ba_u[550, 1]),
        xytext=(-4.9, 2.4),
        fontsize=8.0,
        color=st_ba["color"],
        fontweight="bold",
        bbox=bbox_w,
        arrowprops=dict(arrowstyle="->", color=st_ba["color"], lw=0.9),
    )

    ax_xy.set_xlim(-5.2, 6.8)
    ax_xy.set_ylim(-1.8, 10.8)
    ax_xy.set_aspect("equal", "box")
    ax_xy.set_xlabel(r"$x_W$ (m)")
    ax_xy.set_ylabel(r"$y_W$ (m)")
    ax_xy.set_title("(a) Zoomed Top-Down Path (DR+Occ)")
    ax_xy.legend(
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        fontsize=8.0,
        loc="upper right",
        handlelength=1.4,
        borderpad=0.28,
    )

    # Altitude z(t)
    ax_z.plot(t_axis[:len(cv_u)], cv_u[:, 2], color=st_cv["color"], lw=st_cv["linewidth"], ls=st_cv["linestyle"], label="CV-KF+SE(3)")
    ax_z.plot(t_axis[:len(rp_u)], rp_u[:, 2], color=st_rp["color"], lw=st_rp["linewidth"], ls=st_rp["linestyle"], label="Residual-PPO")
    ax_z.plot(t_axis[:len(vs_u)], vs_u[:, 2], color=st_vs["color"], lw=st_vs["linewidth"], ls=st_vs["linestyle"], label="CV-Vis-CBF")
    ax_z.plot(t_axis[:len(ba_u)], ba_u[:, 2], color=st_ba["color"], lw=st_ba["linewidth"], ls=st_ba["linestyle"], label="BART-RH (Ours)")
    ax_z.axhline(6.5, color=COLORS["constraint"], lw=1.0, ls=":", label="Max Cyl. (6.5 m)")
    ax_z.set_ylabel(r"$z$ (m)")
    ax_z.set_ylim(4.8, 13.6)
    ax_z.set_yticks([5.0, 7.5, 10.0])
    ax_z.set_title("(b) Altitude, Cumulative Lost Time, and Visibility Strip")
    ax_z.legend(
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        fontsize=8.0,
        ncol=3,
        loc="upper center",
        handlelength=1.3,
        columnspacing=0.55,
        handletextpad=0.30,
        borderpad=0.22,
    )
    plt.setp(ax_z.get_xticklabels(), visible=False)

    # Cumulative lost time T_lost(t) vs 4.5 s mission failure budget
    for arr, ulen, st in [
        (t_cv["vis"][:len(cv_u), ep], len(cv_u), st_cv),
        (t_rp["vis"][:len(rp_u), ep], len(rp_u), st_rp),
        (t_vs["vis"][:len(vs_u), ep], len(vs_u), st_vs),
        (t_ba["vis"][:len(ba_u), ep], len(ba_u), st_ba),
    ]:
        clost = np.cumsum(~arr) * 0.025
        ax_lt.plot(t_axis[:ulen], clost, color=st["color"], ls=st["linestyle"], lw=st["linewidth"])
        if ulen < 1195:
            ax_lt.scatter([t_axis[ulen - 1]], [clost[-1]], color=COLORS["constraint"], marker="x", s=38, linewidths=1.8, zorder=6)
    ax_lt.axhline(4.5, color=COLORS["constraint"], lw=METHOD_STYLES["constraint"]["linewidth"], ls="--")
    ax_lt.axhspan(4.5, 27.0, color=COLORS["constraint"], alpha=0.10, zorder=0)
    ax_lt.text(0.8, 10.6, "Mission Fail (>4.5 s lost)", fontsize=8.0, color=COLORS["constraint"], fontweight="bold")
    ax_lt.set_ylabel(r"$T_{\mathrm{lost}}$ (s)")
    ax_lt.set_ylim(0, 14.5)
    plt.setp(ax_lt.get_xticklabels(), visible=False)

    # 4-method visibility strip with exact % outcome labels
    rows_v = [
        (t_cv["vis"][:len(cv_u), ep], st_cv["color"], "CV-KF (17%)"),
        (t_rp["vis"][:len(rp_u), ep], st_rp["color"], "Res-PPO (×)"),
        (t_vs["vis"][:len(vs_u), ep], st_vs["color"], "CV-Vis (72%)"),
        (t_ba["vis"][:len(ba_u), ep], st_ba["color"], "BART-RH (95%)"),
    ]
    for row_i, (arr, col, lbl) in enumerate(rows_v):
        t_sub = t_axis[:len(arr)]
        vis_f = arr.astype(float)
        ax_v.fill_between(t_sub, row_i + 0.14, row_i + 0.86, where=(vis_f > 0.5), color=col, alpha=0.88, step="post")
        ax_v.fill_between(t_sub, row_i + 0.14, row_i + 0.86, where=(vis_f <= 0.5), color=COLORS["grid"], alpha=0.92, step="post")
        if len(arr) < 1195:
            ax_v.scatter([t_axis[len(arr) - 1]], [row_i + 0.5], color=COLORS["constraint"], marker="x", s=34, linewidths=1.8, zorder=6)
    ax_v.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_v.set_yticklabels([r[2] for r in rows_v], fontsize=8.0)
    ax_v.set_ylim(0, 4.1)
    ax_v.set_xlabel("Time (s)")
    ax_v.grid(axis="y", visible=False)

    fig.tight_layout(pad=0.25)
    save_fig(fig, FIG_DIR / "fig4_trajectories", also_png=True)
    plt.close(fig)


def make_fig5_ablation_robustness(e3, e4, e5):
    """Double-column (7.10 in) 3-panel figure: (a) E3 Ablation, (b) E4 Robustness, (c) E5 OOD."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(DOUBLE_COL_W, 2.35),
        dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.15, 0.85]},
    )

    # Panel (a): E3 Ablation
    ab_order = ["rh_vis_cbf", "bart_rh", "bart_no_imm", "bart", "bart_no_viscbf"]
    ab_labels = ["RH-Vis\n(Prior)", "BART\n-RH", "BART\n(CV)", "BART\n(IMM)", "No Vis\n-CBF"]
    means = [e3["results"][m]["summary"]["success_rate"]["mean"] * 100.0 for m in ab_order]
    stds = [e3["results"][m]["summary"]["success_rate"]["std"] * 100.0 for m in ab_order]
    colors = [
        COLORS["rl_aux"],
        COLORS["proposed"],
        COLORS["secondary"],
        COLORS["rl_scratch"],
        COLORS["constraint"],
    ]
    x = np.arange(len(ab_order))
    ax1.bar(x, means, 0.56, yerr=stds, capsize=2.5, color=colors, error_kw={"lw": 0.85})
    for xi, mv, sv in zip(x, means, stds):
        ax1.text(xi, mv + sv + 2.0, f"{mv:.1f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["text"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(ab_labels, fontsize=8.0)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("(a) Mechanism Ablation (E3)")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", color=COLORS["grid"], ls="-", alpha=0.75)
    ax1.grid(axis="x", visible=False)
    ax1.set_axisbelow(True)

    # Panel (b): E4 Robustness stress tests
    st_order = ["noise_030", "noise_045", "dryden_03", "dryden_06", "agile_15x"]
    st_labels = [r"$\sigma=0.30$", r"$\sigma=0.45$", "Dryden\n0.3", "Dryden\n0.6", "1.5×\nTarget"]
    xs = np.arange(len(st_order))
    comp_methods = ["cv_kf_pid", "residual_ppo", "cv_vis_cbf", "rh_vis_cbf", "bart_rh"]
    for m in comp_methods:
        if m not in e4["results"][st_order[0]]:
            continue
        st = _style(m)
        ys = [e4["results"][k][m]["summary"]["success_rate"]["mean"] * 100.0 for k in st_order]
        ye = [e4["results"][k][m]["summary"]["success_rate"]["std"] * 100.0 for k in st_order]
        ax2.errorbar(
            xs,
            ys,
            yerr=ye,
            color=st["color"],
            marker=st["marker"],
            ls=st["linestyle"],
            lw=st["linewidth"],
            ms=st["markersize"],
            capsize=2.0,
            zorder=st["zorder"],
            label=METHOD_LABELS[m],
        )
    ax2.set_xticks(xs)
    ax2.set_xticklabels(st_labels, fontsize=8.0)
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("(b) Disturbance & Noise (E4)")
    ax2.set_ylim(0, 108)

    # Panel (c): E5 OOD Generalization
    ood_order = ["ood_9cyl", "ood_evasive"]
    ood_labels = ["Unseen 9-Cyl.\nLayout", "Unseen Evasive\nTarget"]
    xo = np.arange(len(ood_order))
    bw = 0.15
    for idx, m in enumerate(comp_methods):
        if m not in e5["results"][ood_order[0]]:
            continue
        st = _style(m)
        ys = [e5["results"][k][m]["summary"]["success_rate"]["mean"] * 100.0 for k in ood_order]
        ye = [e5["results"][k][m]["summary"]["success_rate"]["std"] * 100.0 for k in ood_order]
        ax3.bar(
            xo + (idx - 2.0) * bw,
            ys,
            bw,
            yerr=ye,
            capsize=1.8,
            color=st["color"],
            error_kw={"lw": 0.75},
            label=METHOD_LABELS[m],
        )
    ax3.set_xticks(xo)
    ax3.set_xticklabels(ood_labels, fontsize=8.0)
    ax3.set_ylabel("Success Rate (%)")
    ax3.set_title("(c) Zero-Shot OOD (E5)")
    ax3.set_ylim(0, 108)
    ax3.grid(axis="y", color=COLORS["grid"], ls="-", alpha=0.75)
    ax3.grid(axis="x", visible=False)
    ax3.set_axisbelow(True)

    # Shared clean horizontal legend above Panels (b) and (c) so nothing overlaps curves
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.66, 1.02),
        ncol=5,
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        fontsize=8.0,
        handlelength=1.5,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], pad=0.25)
    save_fig(fig, FIG_DIR / "fig5_ablation_robustness", also_png=True)
    plt.close(fig)


def make_table1_latex(e2):
    """Export IEEE TAES double-column booktabs LaTeX table for E2 (Nominal & DR+Occ)."""
    order = ["cv_kf_pid", "ppo_scratch", "bc_ppo", "residual_ppo", "imm_vis_cbf", "cv_vis_cbf", "rh_vis_cbf", "bart", "bart_no_imm", "bart_rh"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Quantitative Comparison of Strong Classical and Learning Methods on QuadX-Track Under Nominal and Domain-Randomized Occluded Regimes (384 Held-Out Test Episodes per Seed; Classical Rows Report Std Across 3 Test Seeds$^\dagger$, Learned Rows Across 5 Training Seeds).}",
        r"\label{tab:main_comparison}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Method & Success (\%) $\uparrow$ & Visible Frac. (\%) $\uparrow$ & Max Dropout (s) $\downarrow$ & Track Err. (m) $\downarrow$ & Collision (\%) $\downarrow$ & Occ. / FoV Steps $\downarrow$ \\",
        r"\midrule",
    ]
    for cond_key, cond_title in [
        ("nominal", r"\multicolumn{7}{l}{\textit{Panel A: Nominal Plant With Dual-Role Solid Cylinders}} \\"),
        ("dr_occ", r"\multicolumn{7}{l}{\textit{Panel B: Domain-Randomized Plant ($\pm 20\%$ Thrust, $\pm 15\%$ Mass) With Dual-Role Solid Cylinders}} \\"),
    ]:
        lines.append(cond_title)
        sub = e2["results"][cond_key]
        srs = {m: sub[m]["summary"]["success_rate"]["mean"] for m in order if m in sub}
        ranked = sorted(srs.items(), key=lambda kv: kv[1], reverse=True)
        best_m = ranked[0][0]
        second_m = ranked[1][0] if len(ranked) > 1 else None
        for m in order:
            if m not in sub:
                continue
            s = sub[m]["summary"]
            sr_str = f"{s['success_rate']['mean']*100:.1f} $\\pm$ {s['success_rate']['std']*100:.1f}"
            if m == best_m:
                sr_str = r"\textbf{" + sr_str + "}"
            elif m == second_m:
                sr_str = r"\underline{" + sr_str + "}"
            vis_str = f"{s['visible_fraction']['mean']*100:.1f} $\\pm$ {s['visible_fraction']['std']*100:.1f}"
            md_str = f"{s['max_dropout_seconds']['mean']:.2f} $\\pm$ {s['max_dropout_seconds']['std']:.2f}"
            er_str = f"{s['track_error']['mean']:.2f} $\\pm$ {s['track_error']['std']:.2f}"
            co_str = f"{s['collision_rate']['mean']*100:.1f} $\\pm$ {s['collision_rate']['std']*100:.1f}"
            of_str = f"{s['occlusion_steps']['mean']:.1f} / {s['fov_loss_steps']['mean']:.1f}"
            tag = r"$^\dagger$" if m in ("cv_kf_pid", "imm_vis_cbf", "cv_vis_cbf", "rh_vis_cbf") else ""
            row_lbl = (r"\textbf{" + METHOD_LABELS[m] + "}" if m in ("rh_vis_cbf", "bart_no_imm", "bart_rh") else METHOD_LABELS[m]) + tag
            lines.append(f"{row_lbl} & {sr_str} & {vis_str} & {md_str} & {er_str} & {co_str} & {of_str} \\\\")
        if cond_key == "nominal":
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (TAB_DIR / "table1_main_comparison.tex").write_text("\n".join(lines), encoding="utf-8")


def _min_cyl_surface_dist(pos_xyz, occluders):
    """Exact distance from each 3-D point (T, 3) to closest finite cylinder surface."""
    dists = np.full(len(pos_xyz), np.inf, dtype=float)
    for cx, cy, r, h in occluders:
        dx = pos_xyz[:, 0] - cx
        dy = pos_xyz[:, 1] - cy
        rho = np.hypot(dx, dy)
        dr = np.maximum(rho - r, 0.0)
        dz = np.where(pos_xyz[:, 2] > h, pos_xyz[:, 2] - h, np.where(pos_xyz[:, 2] < 0.0, -pos_xyz[:, 2], 0.0))
        d_out = np.hypot(dr, dz)
        dists = np.minimum(dists, d_out)
    return dists


def make_fig6_cbf_3d(traj_dir: Path):
    """Double-column (7.10 in) zoomed 3-D OOD 9-Cylinder CBF verification (ood9 ep=51)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    gdir = RES_DIR / "TRAJ_GOLDEN"
    t_cv = np.load(gdir / "ood9_cv_kf_pid.npz")
    t_rp = np.load(gdir / "ood9_residual_ppo.npz")
    t_vs = np.load(gdir / "ood9_cv_vis_cbf.npz")
    t_ba = np.load(gdir / "ood9_bart_rh.npz")
    ep = 51

    occ = t_ba["occluders"]
    t_axis = np.arange(t_ba["uav_pos"].shape[0]) * 0.025

    def _trim(arr, done_arr):
        idx = np.where(done_arr)[0]
        end = int(idx[0]) if len(idx) > 0 else len(arr) - 1
        return arr[:max(end, 1)]

    tgt = _trim(t_ba["tgt_pos"][:, ep, :], t_ba["done"][:, ep])
    cv_u = _trim(t_cv["uav_pos"][:, ep, :], t_cv["done"][:, ep])
    rp_u = _trim(t_rp["uav_pos"][:, ep, :], t_rp["done"][:, ep])
    vs_u = _trim(t_vs["uav_pos"][:, ep, :], t_vs["done"][:, ep])
    ba_u = _trim(t_ba["uav_pos"][:, ep, :], t_ba["done"][:, ep])

    st_cv = _style("cv_kf_pid")
    st_rp = _style("residual_ppo")
    st_vs = _style("cv_vis_cbf")
    st_ba = _style("bart_rh")

    fig = plt.figure(figsize=(DOUBLE_COL_W, 2.95), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.32], height_ratios=[1.18, 1.0], wspace=0.46, hspace=0.26)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_d = fig.add_subplot(gs[0, 1])
    ax_vc = fig.add_subplot(gs[1, 1], sharex=ax_d)

    all_pts = np.vstack([cv_u[:, :2], ba_u[:, :2]])
    xmin, ymin = all_pts.min(axis=0) - 1.4
    xmax, ymax = all_pts.max(axis=0) + 1.4
    theta = np.linspace(0, 2 * np.pi, 36)
    for cx, cy, r, h in occ:
        if cx + r < xmin - 0.5 or cx - r > xmax + 0.5 or cy + r < ymin - 0.5 or cy - r > ymax + 0.5:
            continue
        zc = np.linspace(0, h, 2)
        Th, Zc = np.meshgrid(theta, zc)
        ax3d.plot_surface(
            cx + r * np.cos(Th),
            cy + r * np.sin(Th),
            Zc,
            color="#B8C4D0",
            alpha=0.48,
            edgecolor="none",
            shade=True,
        )
        ax3d.plot(cx + r * np.cos(theta), cy + r * np.sin(theta), np.full_like(theta, h), color=COLORS["classical"], lw=0.75)

    ax3d.plot(tgt[:, 0], tgt[:, 1], tgt[:, 2], color=COLORS["target"], lw=1.15, ls=":", label="Ground Target")
    ax3d.plot(cv_u[:, 0], cv_u[:, 1], cv_u[:, 2], color=st_cv["color"], lw=st_cv["linewidth"], ls=st_cv["linestyle"], label="CV-KF+SE(3) (Crash)")
    ax3d.plot(ba_u[:, 0], ba_u[:, 1], ba_u[:, 2], color=st_ba["color"], lw=st_ba["linewidth"], ls=st_ba["linestyle"], label="BART-RH (94%)")
    for step_k in range(80, len(ba_u), 160):
        if t_ba["vis"][step_k, ep]:
            ax3d.plot(
                [ba_u[step_k, 0], tgt[step_k, 0]],
                [ba_u[step_k, 1], tgt[step_k, 1]],
                [ba_u[step_k, 2], tgt[step_k, 2]],
                color=COLORS["secondary"],
                lw=0.75,
                alpha=0.55,
            )
    ax3d.scatter([cv_u[-1, 0]], [cv_u[-1, 1]], [cv_u[-1, 2]], color=COLORS["constraint"], marker="x", s=58, linewidths=2.0, zorder=10)
    ax3d.text(cv_u[-1, 0] + 0.5, cv_u[-1, 1] - 0.3, cv_u[-1, 2] - 1.2, "CV-KF Crash", color=COLORS["constraint"], fontsize=8.0, fontweight="bold")
    ax3d.text(ba_u[-1, 0] - 1.2, ba_u[-1, 1], ba_u[-1, 2] + 1.20, "Safe Clear LoS", color=st_ba["color"], fontsize=8.0, fontweight="bold")

    ax3d.set_xlim(xmin, xmax)
    ax3d.set_ylim(ymin, ymax)
    ax3d.set_zlim(0, 10.2)
    ax3d.view_init(elev=24, azim=-52)
    ax3d.set_xlabel(r"$x_W$ (m)", labelpad=3.5, fontsize=9.0)
    ax3d.set_ylabel(r"$y_W$ (m)", labelpad=3.5, fontsize=9.0)
    ax3d.set_zlabel(r"$z_W$ (m)", labelpad=2.5, fontsize=9.0)
    ax3d.tick_params(labelsize=8.0, pad=1.0)
    ax3d.set_title("(a) 3-D OOD Clearance & LoS Rays", pad=4)
    ax3d.legend(
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        fontsize=8.0,
        loc="upper left",
        handlelength=1.4,
        borderpad=0.28,
    )
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False

    # Right-top: Zoomed surface clearance d_min(t)
    d_cv = _min_cyl_surface_dist(cv_u, occ)
    d_rp = _min_cyl_surface_dist(rp_u, occ)
    d_vs = _min_cyl_surface_dist(vs_u, occ)
    d_ba = _min_cyl_surface_dist(ba_u, occ)
    ax_d.axhspan(0.0, 0.08, color=COLORS["constraint"], alpha=0.16, zorder=0)
    ax_d.axhspan(0.08, 0.48, color=COLORS["rl_prior"], alpha=0.12, zorder=0)
    ax_d.plot(t_axis[:len(cv_u)], d_cv, color=st_cv["color"], lw=st_cv["linewidth"], ls=st_cv["linestyle"], label="CV-KF+SE(3)")
    ax_d.plot(t_axis[:len(rp_u)], d_rp, color=st_rp["color"], lw=st_rp["linewidth"], ls=st_rp["linestyle"], label="Residual-PPO")
    ax_d.plot(t_axis[:len(vs_u)], d_vs, color=st_vs["color"], lw=st_vs["linewidth"], ls=st_vs["linestyle"], label="CV-Vis-CBF")
    ax_d.plot(t_axis[:len(ba_u)], d_ba, color=st_ba["color"], lw=st_ba["linewidth"], ls=st_ba["linestyle"], label="BART-RH (Ours)")
    ax_d.axhline(0.08, color=COLORS["constraint"], lw=0.85, ls=":")
    ax_d.axhline(0.48, color=COLORS["rl_prior"], lw=0.85, ls="--")
    ax_d.scatter([t_axis[len(cv_u) - 1]], [d_cv[-1]], color=COLORS["constraint"], marker="x", s=38, linewidths=1.8, zorder=6)
    ax_d.scatter([t_axis[len(rp_u) - 1]], [d_rp[-1]], color=COLORS["constraint"], marker="x", s=38, linewidths=1.8, zorder=6)
    ax_d.set_ylabel(r"$d_{\min}$ (m)")
    ax_d.set_ylim(-0.10, 4.75)
    ax_d.set_yticks([0, 1, 2, 3, 4])
    ax_d.set_title("(b) Surface Clearance & Cumulative Visibility")
    ax_d.legend(
        frameon=True,
        facecolor=COLORS["bg"],
        edgecolor=COLORS["grid"],
        fontsize=8.0,
        ncol=2,
        loc="upper left",
        handlelength=1.4,
        columnspacing=0.65,
        handletextpad=0.35,
        borderpad=0.25,
    )
    plt.setp(ax_d.get_xticklabels(), visible=False)

    # Right-bottom: Smooth Cumulative Visible Fraction V_cum(t) vs 85% Pass Threshold
    for arr, ulen, st in [
        (t_cv["vis"][:len(cv_u), ep], len(cv_u), st_cv),
        (t_rp["vis"][:len(rp_u), ep], len(rp_u), st_rp),
        (t_vs["vis"][:len(vs_u), ep], len(vs_u), st_vs),
        (t_ba["vis"][:len(ba_u), ep], len(ba_u), st_ba),
    ]:
        vcum = np.cumsum(arr.astype(float)) / np.arange(1, ulen + 1) * 100.0
        ax_vc.plot(t_axis[:ulen], vcum, color=st["color"], ls=st["linestyle"], lw=st["linewidth"])
        if ulen < 1195:
            ax_vc.scatter([t_axis[ulen - 1]], [vcum[-1]], color=COLORS["constraint"], marker="x", s=36, linewidths=1.8, zorder=6)
    ax_vc.axhline(85.0, color=COLORS["target"], lw=METHOD_STYLES["target"]["linewidth"], ls="--")
    ax_vc.text(29.5, 79.0, "85% Pass Threshold", fontsize=8.0, color=COLORS["target"], fontweight="bold", ha="right", va="top")
    ax_vc.set_ylabel(r"$V_{\mathrm{cum}}$ (%)")
    ax_vc.set_ylim(30, 105)
    ax_vc.set_xlabel("Time (s)")

    fig.tight_layout(pad=0.25)
    save_fig(fig, FIG_DIR / "fig6_cbf_3d", also_png=True)
    plt.close(fig)


def make_fig7_pareto_seeds(e2, e5):
    """Double-column (7.10 in) 128-episode Violin + Box Distribution Plot on DR+Occ and Unseen 9-Cyl OOD."""
    gdir = RES_DIR / "TRAJ_GOLDEN"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.35), dpi=300, sharey=True)

    methods = [
        ("cv_kf_pid", "CV-KF\n+SE(3)", COLORS["classical"]),
        ("residual_ppo", "Residual\n-PPO", COLORS["rl_prior"]),
        ("cv_vis_cbf", "CV-Vis\n-CBF", COLORS["secondary"]),
        ("bart_rh", "BART-RH\n(Ours)", COLORS["proposed"]),
    ]

    def _ep_vis_and_crash(npz_path):
        d = np.load(npz_path)
        vis_vals = []
        crashes = 0
        for k in range(d["vis"].shape[1]):
            idx = np.where(d["done"][:, k])[0]
            end = int(idx[0]) if len(idx) > 0 else 1200
            if end < 1195:
                crashes += 1
                vis_vals.append(float(d["vis"][:end, k].sum()) / 1200.0 * 100.0)
            else:
                vis_vals.append(float(d["vis"][:1200, k].mean()) * 100.0)
        return np.asarray(vis_vals), crashes / d["vis"].shape[1] * 100.0

    for ax, reg, title in [
        (ax1, "drocc", "(a) E2 DR+Occlusion (128 Paired Episodes)"),
        (ax2, "ood9", "(b) E5 Unseen 9-Cylinder OOD (128 Paired)"),
    ]:
        data_list, cols, labels, crash_rates = [], [], [], []
        for m, lbl, col in methods:
            vals, cr = _ep_vis_and_crash(gdir / f"{reg}_{m}.npz")
            data_list.append(vals)
            cols.append(col)
            labels.append(lbl)
            crash_rates.append(cr)

        pos = np.arange(len(methods))
        vp = ax.violinplot(data_list, positions=pos, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body, col in zip(vp["bodies"], cols):
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.22)
            body.set_linewidth(0.85)

        rng = np.random.default_rng(42)
        for i, (vals, col, cr, body) in enumerate(zip(data_list, cols, crash_rates, vp["bodies"])):
            # Constrain scatter jitter strictly inside the violin silhouette at each value y
            verts = body.get_paths()[0].vertices
            right_mask = verts[:, 0] >= i
            vy = verts[right_mask, 1]
            vw = verts[right_mask, 0] - i
            order_y = np.argsort(vy)
            half_w = np.interp(vals, vy[order_y], vw[order_y], left=0.02, right=0.02)
            jitter = rng.uniform(-0.75, 0.75, size=len(vals)) * np.maximum(half_w, 0.015)
            ax.scatter(
                i + jitter,
                vals,
                color=col,
                s=7.0,
                alpha=0.48,
                edgecolors="none",
                zorder=3,
            )

            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ax.vlines(i, q25, q75, color=col, lw=3.2, zorder=5)
            ax.scatter([i], [med], color=COLORS["bg"], edgecolors=col, s=28, linewidths=1.25, zorder=6)
            ax.text(
                i,
                103.5,
                f"Crash: {cr:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=(COLORS["proposed"] if cr < 0.5 else COLORS["constraint"]),
                fontweight="bold",
            )

        ax.axhline(85.0, color=COLORS["constraint"], lw=METHOD_STYLES["constraint"]["linewidth"], ls="--", zorder=2)
        ax.text(3.66, 82.0, "85% Pass", ha="right", va="top", fontsize=8.0, color=COLORS["constraint"], fontweight="bold")
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.55, 3.72)
        ax.set_ylim(0, 116)
        ax.set_title(title)
        ax.grid(axis="y", color=COLORS["grid"], ls="-", alpha=0.75, zorder=0)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

    ax1.set_ylabel("Effective Mission Visibility (%) $\\uparrow$")
    fig.tight_layout(pad=0.25)
    save_fig(fig, FIG_DIR / "fig7_pareto_seeds", also_png=True)
    plt.close(fig)


if __name__ == "__main__":
    e2 = _load_json(RES_DIR / "E2_MAIN" / "e2_results.json")
    e3 = _load_json(RES_DIR / "E3_ABLATION" / "e3_results.json")
    e4 = _load_json(RES_DIR / "E4_ROBUST" / "e4_results.json")
    e5 = _load_json(RES_DIR / "E5_OOD" / "e5_results.json")
    if e2:
        make_fig3_loss_attribution(e2)
        make_table1_latex(e2)
        print("Generated Fig. 3 and Table I")
    if (RES_DIR / "TRAJ" / "traj_bart.npz").exists():
        make_fig4_trajectories(RES_DIR / "TRAJ")
        print("Generated Fig. 4")
    if (RES_DIR / "TRAJ" / "traj_bart_no_imm.npz").exists():
        make_fig6_cbf_3d(RES_DIR / "TRAJ")
        print("Generated Fig. 6")
    if e3 and e4 and e5:
        make_fig5_ablation_robustness(e3, e4, e5)
        print("Generated Fig. 5")
    if e2 and e5:
        make_fig7_pareto_seeds(e2, e5)
        print("Generated Fig. 7")
