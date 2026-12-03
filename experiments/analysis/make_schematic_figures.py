"""Generate classic scholarly IEEE TAES vector schematics:
  - Fig. 1: True 3-D Isometric Quadrotor-FoV-Cylinder Occlusion & CBF Geometry
  - Fig. 2: Visual, Low-Text, Iconographic 3-Zone BART Framework

Strictly follows taes_style.py (Times New Roman + STIX math, 1:1 IEEE column
widths SINGLE_COL_W=3.45 in / DOUBLE_COL_W=7.10 in, mandatory AerospaceRL
palette, >= 8.0 pt annotations).
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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

OUT_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "images" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _draw_3d_cylinder(
    ax,
    cx,
    cy,
    r,
    h,
    fc="#DCE5EE",
    ec=COLORS["classical"],
    alpha=0.72,
    lw=0.65,
    ls="-",
    n_seg=28,
):
    """Draw a clean 3-D vertical cylinder with top/bottom rims."""
    theta = np.linspace(0, 2 * np.pi, n_seg)
    xs = cx + r * np.cos(theta)
    ys = cy + r * np.sin(theta)
    Z = np.array([[0.0, h]] * n_seg)
    X = np.column_stack([xs, xs])
    Y = np.column_stack([ys, ys])
    ax.plot_surface(X, Y, Z, color=fc, alpha=alpha, shade=True, linewidth=0, antialiased=True)
    top_verts = [list(zip(xs, ys, np.full_like(xs, h)))]
    ax.add_collection3d(
        Poly3DCollection(
            top_verts,
            facecolor="#CBD8E6",
            edgecolor=ec,
            lw=lw,
            alpha=min(alpha + 0.15, 0.95),
        )
    )
    ax.plot(xs, ys, np.zeros_like(xs), color=ec, lw=lw * 0.85, ls=ls)


def _draw_3d_quadrotor(
    ax,
    pos,
    scale=0.55,
    color=COLORS["proposed"],
    rotor_color=COLORS["secondary"],
    ls="-",
    alpha=1.0,
):
    """Draw a crisp 3-D X-frame micro-quadrotor with 4 rotor discs."""
    x, y, z = pos
    d = scale * 0.72
    arms = [((x - d, y - d, z), (x + d, y + d, z)), ((x - d, y + d, z), (x + d, y - d, z))]
    for p1, p2 in arms:
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color=color,
            lw=METHOD_STYLES["proposed"]["linewidth"],
            ls=ls,
            alpha=alpha,
            zorder=15,
        )
    th = np.linspace(0, 2 * np.pi, 18)
    rr = scale * 0.34
    for dx, dy in [(-d, -d), (d, d), (-d, d), (d, -d)]:
        rx = x + dx + rr * np.cos(th)
        ry = y + dy + rr * np.sin(th)
        rz = np.full_like(th, z + 0.08)
        ax.plot(rx, ry, rz, color=rotor_color, lw=0.9, ls=ls, alpha=alpha, zorder=16)


def make_fig1_3d_geometry():
    """Single-column (3.45 in) crisp 3-D isometric scene of QuadX-Track."""
    fig = plt.figure(figsize=(SINGLE_COL_W, 2.55), dpi=300)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(COLORS["bg"])
    fig.patch.set_facecolor(COLORS["bg"])

    ax.view_init(elev=22, azim=-58)
    ax.set_xlim(-3.2, 5.2)
    ax.set_ylim(-3.2, 4.0)
    ax.set_zlim(0.0, 7.8)
    ax.set_box_aspect((1.18, 1.0, 0.90))

    # Ground plane grid
    gx = np.linspace(-3.0, 5.0, 9)
    gy = np.linspace(-3.0, 4.0, 8)
    for x in gx:
        ax.plot([x, x], [-3.0, 4.0], [0, 0], color=COLORS["grid"], lw=0.45, zorder=0)
    for y in gy:
        ax.plot([-3.0, 5.0], [y, y], [0, 0], color=COLORS["grid"], lw=0.45, zorder=0)
    ax.plot(
        [-3.0, 5.0, 5.0, -3.0, -3.0],
        [-3.0, -3.0, 4.0, 4.0, -3.0],
        [0, 0, 0, 0, 0],
        color="#B8C4D0",
        lw=0.75,
        zorder=1,
    )

    # World frame triad at (-2.7, -2.7, 0)
    ox, oy, oz = -2.7, -2.7, 0.05
    ax.quiver(ox, oy, oz, 1.25, 0, 0, color=COLORS["classical"], lw=0.95, arrow_length_ratio=0.22)
    ax.quiver(ox, oy, oz, 0, 1.25, 0, color=COLORS["classical"], lw=0.95, arrow_length_ratio=0.22)
    ax.quiver(ox, oy, oz, 0, 0, 1.45, color=COLORS["classical"], lw=0.95, arrow_length_ratio=0.22)
    ax.text(ox + 1.40, oy - 0.18, oz, r"$x_W$", fontsize=8.5, color=COLORS["text"])
    ax.text(ox - 0.12, oy + 1.42, oz, r"$y_W$", fontsize=8.5, color=COLORS["text"])
    ax.text(ox - 0.18, oy - 0.12, oz + 1.62, r"$z_W$", fontsize=8.5, color=COLORS["text"])

    # Secondary background cylinder
    _draw_3d_cylinder(ax, -2.2, 2.7, r=0.55, h=4.2, fc="#E8EEF3", ec="#8A99A8", alpha=0.55, lw=0.5)

    # Primary dual-role solid cylinder
    cx, cy, cr, ch = 0.5, 0.2, 0.80, 5.0
    _draw_3d_cylinder(ax, cx, cy, r=cr, h=ch, fc="#D6E1EC", ec=COLORS["classical"], alpha=0.82, lw=0.8)

    # Dashed crimson CBF safety boundary shell around primary cylinder
    th = np.linspace(0, 2 * np.pi, 32)
    r_cbf = cr + 0.36
    ax.plot(
        cx + r_cbf * np.cos(th),
        cy + r_cbf * np.sin(th),
        np.full_like(th, ch + 0.32),
        color=COLORS["constraint"],
        lw=METHOD_STYLES["constraint"]["linewidth"],
        ls="--",
    )
    ax.plot(
        cx + r_cbf * np.cos(th),
        cy + r_cbf * np.sin(th),
        np.full_like(th, 0.05),
        color=COLORS["constraint"],
        lw=0.75,
        ls="--",
    )
    for ang in [0.22 * np.pi, 1.22 * np.pi]:
        ax.plot(
            [cx + r_cbf * np.cos(ang)] * 2,
            [cy + r_cbf * np.sin(ang)] * 2,
            [0.05, ch + 0.32],
            color=COLORS["constraint"],
            lw=0.75,
            ls="--",
        )

    # Ground target path and current target position
    t_s = np.linspace(0, 1, 30)
    path_x = 1.6 + 1.9 * t_s
    path_y = -2.2 + 2.4 * t_s + 0.55 * np.sin(np.pi * t_s)
    ax.plot(path_x, path_y, np.full_like(t_s, 0.08), color=COLORS["target"], lw=1.2, ls=":")
    pt = np.array([3.3, 0.25, 0.15])
    ax.scatter([pt[0]], [pt[1]], [pt[2]], color=COLORS["target"], s=28, marker="s", zorder=12)
    ax.quiver(pt[0], pt[1], pt[2], 0.95, 0.55, 0, color=COLORS["target"], lw=1.15, arrow_length_ratio=0.28)

    # Ghost fixed-offset UAV (occluded behind cylinder)
    u_occ = np.array([-1.75, 0.10, 4.9])
    _draw_3d_quadrotor(
        ax,
        u_occ,
        scale=0.48,
        color=COLORS["classical"],
        rotor_color="#7A8794",
        ls="--",
        alpha=0.80,
    )
    ax.plot(
        [u_occ[0], pt[0]],
        [u_occ[1], pt[1]],
        [u_occ[2], pt[2]],
        color=COLORS["constraint"],
        lw=1.25,
        ls=":",
        zorder=10,
    )

    # Active repositioned UAV (BART)
    u_bart = np.array([2.65, 0.15, 6.75])
    _draw_3d_quadrotor(
        ax,
        u_bart,
        scale=0.58,
        color=COLORS["proposed"],
        rotor_color=COLORS["secondary"],
        ls="-",
        alpha=1.0,
    )

    # 3-D Translucent Nadir FoV Cone from BART UAV down to ground plane
    cone_r = (u_bart[2] - 0.05) * np.tan(np.deg2rad(26.0)) * 0.60
    th_c = np.linspace(0, 2 * np.pi, 32)
    fx = u_bart[0] + cone_r * np.cos(th_c)
    fy = u_bart[1] + cone_r * np.sin(th_c)
    fz = np.full_like(th_c, 0.03)
    ax.plot(fx, fy, fz, color=COLORS["secondary"], lw=0.95, ls="-.")
    cone_facets = [
        [(u_bart[0], u_bart[1], u_bart[2]), (fx[i], fy[i], fz[i]), (fx[i + 1], fy[i + 1], fz[i + 1])]
        for i in range(len(th_c) - 1)
    ]
    ax.add_collection3d(Poly3DCollection(cone_facets, facecolor=COLORS["secondary"], alpha=0.13, edgecolor="none"))
    for ang_deg in [145, 325]:
        a = np.deg2rad(ang_deg)
        ax.plot(
            [u_bart[0], u_bart[0] + cone_r * np.cos(a)],
            [u_bart[1], u_bart[1] + cone_r * np.sin(a)],
            [u_bart[2], 0.03],
            color=COLORS["secondary"],
            lw=0.70,
            ls="-.",
            alpha=0.75,
        )
    ax.plot(
        [u_bart[0], u_bart[0]],
        [u_bart[1], u_bart[1]],
        [u_bart[2], 0.03],
        color=COLORS["secondary"],
        lw=0.65,
        ls="--",
        alpha=0.70,
    )

    # Clear LoS ray from BART to Target
    ax.plot(
        [u_bart[0], pt[0]],
        [u_bart[1], pt[1]],
        [u_bart[2], pt[2]],
        color=COLORS["proposed"],
        lw=1.55,
        zorder=14,
    )

    # Curved 3-D amber active repositioning arc
    s = np.linspace(0.06, 0.92, 24)
    arc_x = (1 - s) * u_occ[0] + s * u_bart[0]
    arc_y = (1 - s) * u_occ[1] + s * u_bart[1] - 0.55 * np.sin(np.pi * s)
    arc_z = (1 - s) * u_occ[2] + s * u_bart[2] + 1.15 * np.sin(np.pi * s)
    ax.plot(arc_x, arc_y, arc_z, color=COLORS["rl_prior"], lw=1.65, zorder=16)
    ax.quiver(
        arc_x[-2],
        arc_y[-2],
        arc_z[-2],
        arc_x[-1] - arc_x[-2],
        arc_y[-1] - arc_y[-2],
        arc_z[-1] - arc_z[-2],
        color=COLORS["rl_prior"],
        lw=1.65,
        arrow_length_ratio=0.95,
        zorder=16,
    )

    # Clean, non-overlapping 2D annotations (>= 8.0 pt at 1:1 print width)
    bbox_w = dict(facecolor=COLORS["bg"], edgecolor="none", pad=0.6, alpha=0.88)
    ax.text2D(
        0.74,
        0.81,
        r"BART UAV $\mathbf{p}$",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["proposed"],
        ha="center",
        bbox=bbox_w,
    )
    ax.text2D(
        0.18,
        0.74,
        "Fixed-offset\n(occluded)",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["classical"],
        ha="center",
        bbox=bbox_w,
    )
    ax.text2D(
        0.46,
        0.92,
        "Active LoS repositioning",
        transform=ax.transAxes,
        fontsize=8.5,
        color=COLORS["rl_prior"],
        ha="center",
        fontweight="bold",
        bbox=bbox_w,
    )
    ax.text2D(
        0.15,
        0.47,
        "Blocked LoS\n" + r"($y_t=0$)",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["constraint"],
        ha="center",
        bbox=bbox_w,
    )
    ax.text2D(
        0.44,
        0.65,
        r"CBF $h_i(\mathbf{p})\geq 0$",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["constraint"],
        ha="center",
        bbox=bbox_w,
        zorder=100,
    )
    ax.text2D(
        0.34,
        0.31,
        "Solid\ncylinder",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["classical"],
        ha="center",
        bbox=bbox_w,
        zorder=100,
    )
    ax.text2D(
        0.84,
        0.52,
        "Clear LoS\n" + r"($y_t=1$)",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["proposed"],
        ha="center",
        bbox=bbox_w,
    )
    ax.text2D(
        0.85,
        0.24,
        r"FoV $30^\circ$",
        transform=ax.transAxes,
        fontsize=8.0,
        color=COLORS["secondary"],
        ha="center",
        bbox=bbox_w,
    )
    ax.text2D(
        0.68,
        0.10,
        r"Target $\mathbf{p}_t$",
        transform=ax.transAxes,
        fontsize=8.5,
        color=COLORS["target"],
        ha="center",
        fontweight="bold",
        bbox=bbox_w,
    )

    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    save_fig(fig, OUT_DIR / "fig1_problem_geometry", also_png=True)
    plt.close(fig)


def make_fig2_visual_framework():
    """Double-column (7.10 in) visual, iconographic, low-text BART architecture."""
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 2.50), dpi=300)
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 5.65)
    ax.axis("off")

    def zone(x, y, w, h, title, fc=COLORS["panel_bg"], ec=COLORS["grid"]):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.14",
                facecolor=fc,
                edgecolor=ec,
                lw=0.95,
                zorder=0,
            )
        )
        ax.text(
            x + 0.16,
            y + h - 0.14,
            title,
            fontsize=9.0,
            fontweight="bold",
            color=COLORS["text"],
            va="top",
        )

    def card(x, y, w, h, title, fc=COLORS["bg"], ec=COLORS["classical"], lw=1.0, tc=COLORS["proposed"]):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.10",
                facecolor=fc,
                edgecolor=ec,
                lw=lw,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.14,
            title,
            fontsize=8.5,
            fontweight="bold",
            color=tc,
            ha="center",
            va="top",
            zorder=4,
        )

    def arrow(p1, p2, color=COLORS["proposed"], ls="-", lw=1.15):
        ax.add_patch(
            FancyArrowPatch(
                p1,
                p2,
                arrowstyle="-|>",
                color=color,
                ls=ls,
                lw=lw,
                mutation_scale=9.5,
                zorder=5,
            )
        )

    # --- Three Zones ---
    zone(0.10, 0.80, 2.72, 4.72, "A. POMDP Input")
    zone(3.12, 0.80, 7.64, 4.72, "B. BART Controller (40 Hz Onboard)", fc="#F2F6FA", ec=COLORS["rl_aux"])
    zone(11.06, 0.80, 3.04, 4.72, "C. 6-DoF Plant")

    # ================= ZONE A: Visual Sensor & Map =================
    card(0.24, 3.05, 2.44, 1.88, r"Public Obs. $\mathbf{o}_t\in\mathbb{R}^{25}$", ec=COLORS["classical"])
    ax.add_patch(
        Wedge(
            (0.84, 4.30),
            0.78,
            240,
            300,
            facecolor=COLORS["secondary"],
            alpha=0.22,
            edgecolor=COLORS["secondary"],
            lw=0.75,
            zorder=3,
        )
    )
    ax.plot(0.84, 4.30, "o", color=COLORS["proposed"], ms=3.4, zorder=4)
    ax.plot(0.84, 3.64, "s", color=COLORS["target"], ms=3.6, zorder=4)
    ax.text(1.90, 4.14, r"$y_t=1:\ \zeta_t$", fontsize=8.0, color=COLORS["proposed"], ha="center", zorder=4)
    ax.text(1.90, 3.70, r"$y_t=0:\ \mathbf{0}$", fontsize=8.0, color=COLORS["constraint"], ha="center", zorder=4)
    ax.text(1.46, 3.22, "No target truth", fontsize=8.0, color=COLORS["classical"], ha="center", style="italic", zorder=4)

    card(0.24, 1.00, 2.44, 1.76, r"Obstacle Map $\mathcal{O}$", ec=COLORS["classical"])
    for cx, cy, rr in [(0.82, 1.78, 0.21), (1.42, 2.00, 0.24), (2.02, 1.72, 0.20)]:
        ax.add_patch(Circle((cx, cy), rr, facecolor="#D6E1EC", edgecolor=COLORS["classical"], lw=0.80, zorder=3))
    ax.text(1.46, 1.18, r"$M$ solid cylinders", fontsize=8.0, color=COLORS["classical"], ha="center", zorder=4)

    # ================= ZONE B: M1, M2, M3 + CBF Shield =================
    # M1: Recursive Belief KF
    card(3.30, 3.05, 3.12, 1.88, "M1: Recursive Belief KF", ec=COLORS["secondary"], lw=1.15, tc=COLORS["secondary"])
    bx0, by0 = 3.52, 3.74
    for idx, (bh, lbl, col) in enumerate(
        [(0.32, "CP", COLORS["secondary"]), (0.64, "CV", COLORS["rl_aux"]), (0.46, "CT", COLORS["proposed"])]
    ):
        ax.add_patch(
            FancyBboxPatch(
                (bx0 + idx * 0.44, by0),
                0.28,
                bh,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                facecolor=col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.text(bx0 + idx * 0.44 + 0.14, by0 - 0.20, lbl, fontsize=8.0, color=COLORS["text"], ha="center", zorder=4)
    th = np.linspace(0, 2 * np.pi, 32)
    ex = 5.62 + 0.46 * np.cos(th)
    ey = 4.02 + 0.25 * np.sin(th)
    ax.fill(ex, ey, color=COLORS["secondary"], alpha=0.20, zorder=3)
    ax.plot(ex, ey, color=COLORS["secondary"], lw=0.90, ls="--", zorder=3)
    ax.plot(5.62, 4.02, "o", color=COLORS["proposed"], ms=3.6, zorder=4)
    ax.annotate(
        "",
        xy=(6.06, 4.20),
        xytext=(5.62, 4.02),
        arrowprops=dict(arrowstyle="-|>", color=COLORS["proposed"], lw=0.95, mutation_scale=7.5),
        zorder=4,
    )
    ax.text(
        4.86,
        3.20,
        r"Belief $\mathbf{b}_t=(\hat{\mathbf{p}}_t,\hat{\mathbf{v}}_t,\mathbf{P}_t,\mu_t)$",
        fontsize=8.0,
        color=COLORS["proposed"],
        ha="center",
        zorder=4,
    )

    # M2: Active Viewpoint Selector
    card(3.30, 1.00, 3.12, 1.76, "M2: Active Viewpoint", ec=COLORS["secondary"], lw=1.15, tc=COLORS["secondary"])
    vcx, vcy = 4.10, 1.74
    ax.add_patch(Circle((vcx + 0.46, vcy + 0.12), 0.20, facecolor="#D6E1EC", edgecolor=COLORS["classical"], lw=0.75, zorder=3))
    angs = np.linspace(0, 2 * np.pi, 9)[:-1]
    ax.scatter(vcx + 0.42 * np.cos(angs), vcy + 0.42 * np.sin(angs), s=8, color="#8AA3BA", zorder=4)
    ax.scatter([vcx], [vcy], s=18, color=COLORS["rl_prior"], edgecolor=COLORS["proposed"], lw=0.6, zorder=5)
    ax.scatter([vcx - 0.42], [vcy], s=22, color=COLORS["proposed"], zorder=5)
    ax.text(5.52, 1.98, "14 candidates\n(+ zenith)", fontsize=8.0, color=COLORS["text"], ha="center", va="center", zorder=4)
    ax.text(
        5.52,
        1.26,
        r"$\mathbf{p}_{\mathrm{ref}}^{\mathrm{vis}},\ z_{\mathrm{des}}$",
        fontsize=8.5,
        color=COLORS["proposed"],
        ha="center",
        fontweight="bold",
        zorder=4,
    )

    # M3: Belief-Residual RL
    card(
        6.94,
        2.62,
        3.62,
        2.31,
        "M3: Belief-Residual RL",
        fc="#EDF3F8",
        ec=COLORS["proposed"],
        lw=1.45,
        tc=COLORS["proposed"],
    )
    layers_x = [7.38, 8.10, 8.82]
    layers_y = [
        [3.12, 3.46, 3.80, 4.14],
        [3.00, 3.31, 3.62, 3.93, 4.24],
        [3.24, 3.62, 4.00],
    ]
    for l_i in range(2):
        for y1 in layers_y[l_i]:
            for y2 in layers_y[l_i + 1]:
                ax.plot([layers_x[l_i], layers_x[l_i + 1]], [y1, y2], color="#8AA8C5", lw=0.48, zorder=3)
    for l_i, (lx, lys) in enumerate(zip(layers_x, layers_y)):
        nc = COLORS["rl_aux"] if l_i < 2 else COLORS["proposed"]
        ax.scatter([lx] * len(lys), lys, s=18, color=nc, edgecolor="white", lw=0.45, zorder=4)
    ax.text(9.78, 3.92, r"$\pi_\theta(\tilde{\mathbf{o}}_t)$", fontsize=9.0, color=COLORS["proposed"], ha="center", fontweight="bold", zorder=4)
    ax.text(9.78, 3.38, r"$\Delta\mathbf{p}_\pi,\ \Delta T_\pi$", fontsize=8.5, color=COLORS["rl_prior"], ha="center", fontweight="bold", zorder=4)
    ax.text(8.75, 2.78, "44-D belief + LoS features", fontsize=8.0, color=COLORS["classical"], ha="center", zorder=4)

    # CBF Safety Shield + SE(3)
    card(
        6.94,
        1.00,
        3.62,
        1.30,
        "CBF Safety Shield + SE(3)",
        fc="#FDF6EC",
        ec=COLORS["rl_prior"],
        lw=1.30,
        tc=COLORS["rl_prior"],
    )
    ax.text(
        8.75,
        1.42,
        r"$\mathbf{v}_d^{\mathrm{safe}}=\mathcal{P}_{\mathrm{CBF}}(\mathbf{v}_d)\rightarrow\mathbf{a}_t\in[-1,1]^4$",
        fontsize=8.0,
        color=COLORS["proposed"],
        ha="center",
        va="center",
        zorder=4,
    )

    # ================= ZONE C: Quadrotor Icon + 6-DoF Plant =================
    card(11.20, 3.05, 2.76, 1.88, "120 Hz Rate PID", ec=COLORS["classical"])
    wx = np.linspace(11.52, 13.64, 40)
    wy = 3.58 + 0.62 * (1.0 - np.exp(-3.5 * (wx - 11.52)) * np.cos(4.2 * (wx - 11.52)))
    ax.plot([11.52, 13.64], [4.20, 4.20], color=COLORS["grid"], lw=0.75, ls="--", zorder=3)
    ax.plot(wx, wy, color=COLORS["secondary"], lw=1.25, zorder=4)
    ax.text(12.58, 3.24, r"$\omega^{\mathrm{cmd}}, T \rightarrow$ 4 rotors", fontsize=8.0, color=COLORS["text"], ha="center", zorder=4)

    card(11.20, 1.00, 2.76, 1.76, "240 Hz QuadX Plant", ec=COLORS["classical"])
    qx, qy = 11.90, 1.86
    for dx, dy in [(-0.28, -0.22), (0.28, 0.22), (-0.28, 0.22), (0.28, -0.22)]:
        ax.plot([qx, qx + dx], [qy, qy + dy], color=COLORS["proposed"], lw=1.40, zorder=4)
        ax.add_patch(
            Circle(
                (qx + dx, qy + dy),
                0.13,
                facecolor=COLORS["secondary"],
                alpha=0.28,
                edgecolor=COLORS["secondary"],
                lw=0.75,
                zorder=4,
            )
        )
    ax.add_patch(Circle((qx, qy), 0.08, facecolor=COLORS["proposed"], zorder=5))
    ax.text(13.18, 1.90, "Thrust/Mass\nDR & Wind", fontsize=8.0, color=COLORS["text"], ha="center", va="center", zorder=4)
    ax.text(12.58, 1.18, "27 g rigid body + target", fontsize=8.0, color=COLORS["classical"], ha="center", zorder=4)

    # ================= ARROWS =================
    arrow((2.68, 3.99), (3.30, 3.99))   # Obs -> M1
    arrow((2.68, 1.88), (3.30, 1.88))   # Map -> M2
    arrow((4.86, 3.05), (4.86, 2.76))   # M1 -> M2
    arrow((6.42, 3.99), (6.94, 3.99))   # M1 -> M3
    arrow((6.42, 1.65), (6.94, 1.65))   # M2 -> CBF
    arrow((8.75, 2.62), (8.75, 2.30))   # M3 -> CBF
    # CBF -> Rate PID clean orthogonal elbow
    ax.plot([10.56, 10.90, 10.90], [1.65, 1.65, 3.99], color=COLORS["proposed"], lw=1.15, zorder=5)
    arrow((10.90, 3.99), (11.20, 3.99))
    arrow((12.58, 3.05), (12.58, 2.76))  # Rate PID -> Plant

    # Closed-loop feedback dashed arrow along bottom
    ax.plot(
        [12.58, 12.58, 1.46, 1.46],
        [1.00, 0.44, 0.44, 0.96],
        color=COLORS["classical"],
        lw=1.0,
        ls="--",
        zorder=3,
    )
    arrow((1.46, 0.82), (1.46, 1.00), color=COLORS["classical"], ls="--", lw=1.0)
    ax.text(
        7.10,
        0.14,
        r"Closed-loop feedback: next 25-D public observation $\mathbf{o}_{t+1}$ (solid: 40 Hz forward pass; dashed: state feedback)",
        fontsize=8.0,
        color=COLORS["classical"],
        ha="center",
    )

    fig.tight_layout(pad=0.06)
    save_fig(fig, OUT_DIR / "fig2_bart_framework", also_png=True)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_3d_geometry()
    make_fig2_visual_framework()
    print("Generated unified TAES Fig. 1 and Fig. 2 in", OUT_DIR)
