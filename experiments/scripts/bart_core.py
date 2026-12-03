"""Core implementation of BART (Belief-Aware Active Repositioning Tracker)
and strong classical baseline IMM-Vis-CBF for QuadX-Track.

Strictly adheres to the 25-D public POMDP observation contract: no target
ground truth is ever read from the environment. All belief states, visibility
scores, and CBF safety projections are computed exclusively from the public
observation and static obstacle geometry.
"""

import math
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

_HERE = Path(__file__).resolve()
for _cand in [
    _HERE.parents[4] / "aerospace-rl-benchmark",
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]:
    if _cand.exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from environments.common.dynamics import COMPUTE_DTYPE  # noqa: E402
from environments.multirotor.track_env import (  # noqa: E402
    ALT_REF,
    FOV_HALF_DEG,
    OCCLUDERS,
    POS_NOISE_STD,
    REF_OFFSET_XY,
    SENSOR_RANGE_MAX,
    SENSOR_RANGE_MIN,
    TARGET_Z,
    UAV_COLLISION_RADIUS,
)
from algorithms.baselines.baselines import QuadXSE3Baseline, _vec  # noqa: E402


# --------------------------------------------------------------------------- #
# Helper geometry: vectorized ray-cylinder occlusion & closest surface point
# --------------------------------------------------------------------------- #
def _occluder_tensors(occluders, device, dtype=COMPUTE_DTYPE):
    """Pack tuple of (cx, cy, radius, height) into (M, 4) tensor."""
    return torch.tensor(occluders, device=device, dtype=dtype)


def ray_occlusion_cost(p_uav, p_tgt, occ_tensor, margin=0.25):
    """Smooth occlusion cost in [0, inf) for rays from p_uav to p_tgt.

    Supports broadcasting: p_uav (..., 3), p_tgt (..., 3), occ_tensor (M, 4).
    Returns:
        blocked_cost: (...) smooth penalty (>0 if ray enters expanded cylinder)
        hard_blocked: (...) bool exact geometric intersection (margin=0)
        min_clearance: (...) signed horizontal clearance to closest occluding cylinder
    """
    # Flatten leading dims for clean broadcasting against M cylinders
    orig_shape = p_uav.shape[:-1]
    u = p_uav.reshape(-1, 3)  # (N, 3)
    t = p_tgt.reshape(-1, 3)  # (N, 3)
    d = t - u  # (N, 3)

    ux, uy, uz = u[:, 0:1], u[:, 1:2], u[:, 2:3]  # (N, 1)
    dx, dy, dz = d[:, 0:1], d[:, 1:2], d[:, 2:3]  # (N, 1)

    cx = occ_tensor[:, 0].unsqueeze(0)  # (1, M)
    cy = occ_tensor[:, 1].unsqueeze(0)
    rad = occ_tensor[:, 2].unsqueeze(0)
    h = occ_tensor[:, 3].unsqueeze(0)

    a = dx * dx + dy * dy  # (N, 1)
    a_safe = a.clamp_min(1e-12)
    vertical = a <= 1e-12

    # Closest point parameter tau along xy segment [0, 1]
    tau = (((cx - ux) * dx + (cy - uy) * dy) / a_safe).clamp(0.0, 1.0)
    tau = torch.where(vertical, torch.zeros_like(tau), tau)
    qx = ux + tau * dx
    qy = uy + tau * dy
    qz = uz + tau * dz

    dist_xy = torch.sqrt((qx - cx) ** 2 + (qy - cy) ** 2 + 1e-12)
    # Signed horizontal clearance from cylinder surface
    horiz_clear = dist_xy - rad  # < 0 means xy ray passes inside cylinder
    # Vertical penetration: ray height at closest xy point vs cylinder height
    z_pen = (h + 0.15 - qz).clamp_min(0.0)
    # Soft vertical gate: 1 when qz < h + margin, smoothly decays above
    z_active = torch.sigmoid((h + margin - qz) * 4.0)

    # Smooth margin-based penetration penalty
    xy_pen = (rad + margin - dist_xy).clamp_min(0.0)
    soft_cost = (xy_pen * z_active).sum(dim=-1) + 0.5 * (
        (rad + margin - dist_xy).clamp_min(0.0) * (z_pen > 0.0).to(u.dtype)
    ).sum(dim=-1)

    # Exact hard intersection check (matches track_env._occluded)
    ox = ux - cx
    oy = uy - cy
    b = ox * dx + oy * dy
    c_val = ox * ox + oy * oy - rad * rad
    disc = b * b - a * c_val
    sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
    t_lo = ((-b - sqrt_disc) / a_safe).clamp(0.0, 1.0)
    t_hi = ((-b + sqrt_disc) / a_safe).clamp(0.0, 1.0)
    t_lo = torch.where(vertical, torch.zeros_like(t_lo), t_lo)
    t_hi = torch.where(vertical, torch.ones_like(t_hi), t_hi)
    xy_hit = torch.where(vertical, c_val < 0.0, (disc > 0.0) & (t_hi > t_lo))
    z0 = uz + t_lo * dz
    z1 = uz + t_hi * dz
    z_hit = (torch.minimum(z0, z1) < h) & (torch.maximum(z0, z1) > 0.0)
    hard_blocked = (xy_hit & z_hit).any(dim=-1)

    # Effective signed ray clearance: positive if clear (either horizontally or vertically above)
    eff_clear = torch.where(qz > h, qz - h, horiz_clear)
    min_clear = eff_clear.min(dim=-1).values

    return (
        soft_cost.reshape(orig_shape),
        hard_blocked.reshape(orig_shape),
        min_clear.reshape(orig_shape),
    )


def cylinder_closest_surface(p, occ_tensor):
    """Compute closest point on each finite cylinder surface and signed distance.

    Args:
        p: (N, 3) UAV world positions
        occ_tensor: (M, 4) [cx, cy, radius, height]
    Returns:
        diff: (N, M, 3) vector from closest surface point s_i to p
        dist: (N, M) Euclidean distance ||p - s_i||
    """
    px, py, pz = p[:, 0:1], p[:, 1:2], p[:, 2:3]  # (N, 1)
    cx = occ_tensor[:, 0].unsqueeze(0)
    cy = occ_tensor[:, 1].unsqueeze(0)
    rad = occ_tensor[:, 2].unsqueeze(0)
    h = occ_tensor[:, 3].unsqueeze(0)

    dx = px - cx
    dy = py - cy
    dxy = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-9)
    inside_xy = dxy <= rad
    sx = torch.where(inside_xy, px, cx + rad * dx / dxy)
    sy = torch.where(inside_xy, py, cy + rad * dy / dxy)
    sz = pz.clamp(torch.zeros_like(h), h)

    diff = torch.stack((px - sx, py - sy, pz - sz), dim=-1)  # (N, M, 3)
    dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))  # (N, M)
    return diff, dist


# --------------------------------------------------------------------------- #
# Module 1: 3-Mode Interacting Multiple Model Kalman Filter (IMM-KF)
# --------------------------------------------------------------------------- #
class IMMKFEstimator:
    """Vectorized 3-mode IMM-KF (Stop/CP, Straight/CV, Maneuver/CT-proxy)
    strictly driven by public observations (p_uav, rel_meas, vis).

    Set ``single_cv=True`` to collapse to a single-model CV-KF for the
    BART-noIMM ablation.
    """

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device,
        sigma_meas: float = POS_NOISE_STD,
        vel_decay_lost: float = 0.65,
        single_cv: bool = False,
    ):
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = device
        self.dtype = COMPUTE_DTYPE
        self.sigma_meas = float(sigma_meas)
        self.vel_decay_lost = float(vel_decay_lost)
        self.single_cv = bool(single_cv)

        n, d, f64 = num_envs, device, COMPUTE_DTYPE
        self.M = 1 if self.single_cv else 3

        # Build mode transition matrices F_m (M, 4, 4) and process noise Q_m (M, 4, 4)
        F_list = []
        Q_list = []
        I2 = torch.eye(2, device=d, dtype=f64)

        def _make_fq(rho_v: float, sigma_a: float):
            F = torch.eye(4, device=d, dtype=f64)
            F[:2, 2:] = I2 * dt
            F[2:, 2:] = I2 * rho_v
            q = sigma_a ** 2
            Q = torch.zeros((4, 4), device=d, dtype=f64)
            Q[:2, :2] = I2 * (dt ** 3 / 3.0) * q
            Q[:2, 2:] = I2 * (dt ** 2 / 2.0) * q
            Q[2:, :2] = I2 * (dt ** 2 / 2.0) * q
            Q[2:, 2:] = I2 * dt * q
            return F, Q

        if self.single_cv:
            f_cv, q_cv = _make_fq(1.0, 1.5)
            F_list.append(f_cv)
            Q_list.append(q_cv)
            self.Pi = torch.ones((1, 1), device=d, dtype=f64)
        else:
            # Mode 0: Stop / Near-Stationary (CP)
            f0, q0 = _make_fq(0.75, 0.20)
            # Mode 1: Straight Cruise (CV)
            f1, q1 = _make_fq(1.00, 0.70)
            # Mode 2: Turning / Agile Maneuver (High-Q CV)
            f2, q2 = _make_fq(0.98, 3.20)
            F_list.extend([f0, f1, f2])
            Q_list.extend([q0, q1, q2])
            self.Pi = torch.tensor(
                [
                    [0.95, 0.03, 0.02],
                    [0.02, 0.94, 0.04],
                    [0.02, 0.04, 0.94],
                ],
                device=d,
                dtype=f64,
            )

        self.F = torch.stack(F_list, dim=0)  # (M, 4, 4)
        self.Q = torch.stack(Q_list, dim=0)  # (M, 4, 4)
        self.R = I2 * (self.sigma_meas ** 2)  # (2, 2)

        # Per-mode state and covariance
        self.x = torch.zeros((n, self.M, 4), device=d, dtype=f64)
        self.P = torch.eye(4, device=d, dtype=f64).reshape(1, 1, 4, 4).repeat(n, self.M, 1, 1) * 1e3
        self.mu = torch.full((n, self.M), 1.0 / self.M, device=d, dtype=f64)

        # Fused outputs
        self.x_hat = torch.zeros((n, 4), device=d, dtype=f64)
        self.P_hat = torch.eye(4, device=d, dtype=f64).unsqueeze(0).repeat(n, 1, 1) * 1e3
        self.z_hat = torch.full((n,), TARGET_Z, device=d, dtype=f64)
        self.initialized = torch.zeros(n, device=d, dtype=torch.bool)
        self.since_seen = torch.zeros(n, device=d, dtype=f64)

        self._prior_P = torch.zeros((4, 4), device=d, dtype=f64)
        self._prior_P[:2, :2] = I2 * (self.sigma_meas ** 2)
        self._prior_P[2:, 2:] = I2 * (0.6 ** 2)

    def reset_idx(self, mask: torch.Tensor):
        if not bool(mask.any()):
            return
        self.x[mask] = 0.0
        self.P[mask] = torch.eye(4, device=self.device, dtype=self.dtype) * 1e3
        self.mu[mask] = 1.0 / self.M
        self.x_hat[mask] = 0.0
        self.P_hat[mask] = torch.eye(4, device=self.device, dtype=self.dtype) * 1e3
        self.z_hat[mask] = TARGET_Z
        self.initialized[mask] = False
        self.since_seen[mask] = 0.0

    def step(self, p_uav: torch.Tensor, rel_meas: torch.Tensor, vis: torch.Tensor):
        """Update belief from public observation only.

        Args:
            p_uav: (N, 3) world position
            rel_meas: (N, 3) noisy relative target measurement (zero when vis=False)
            vis: (N,) bool visibility flag
        """
        p_uav = p_uav.to(device=self.device, dtype=self.dtype)
        rel_meas = rel_meas.to(device=self.device, dtype=self.dtype)
        vis = vis.to(device=self.device, dtype=torch.bool)
        n = p_uav.shape[0]
        y = p_uav + rel_meas  # valid only where vis is True
        y_xy = y[:, :2]

        # ---- 1. Interaction / Mixing (skip if M == 1) ---------------------
        if self.M > 1:
            # c_j = sum_i mu_i * Pi_{ij}  -> (N, M)
            c = (self.mu @ self.Pi).clamp_min(1e-12)
            # mu_{i|j} = mu_i * Pi_{ij} / c_j -> (N, M, M) [n, i, j]
            mu_cond = (self.mu.unsqueeze(2) * self.Pi.unsqueeze(0)) / c.unsqueeze(1)
            # Mixed state x0_j = sum_i mu_{i|j} * x_i -> (N, M, 4)
            x0 = torch.einsum("nij,nid->njd", mu_cond, self.x)
            diff = self.x.unsqueeze(2) - x0.unsqueeze(1)  # (N, M_i, M_j, 4)
            spread = torch.einsum("nijd,nije->nijde", diff, diff)
            P0 = torch.einsum("nij,nide->njde", mu_cond, self.P) + torch.einsum(
                "nij,nijde->njde", mu_cond, spread
            )
        else:
            c = self.mu
            x0 = self.x
            P0 = self.P

        # ---- 2. Mode-conditioned prediction -------------------------------
        x_pred = torch.einsum("mde,nme->nmd", self.F, x0)
        FP = torch.einsum("mde,nmef->nmdf", self.F, P0)
        P_pred = torch.einsum("nmdf,mgf->nmdg", FP, self.F) + self.Q.unsqueeze(0)

        # Gentle velocity damping during dropout to prevent runaway coasting
        lost = self.initialized & ~vis
        if bool(lost.any()):
            decay = math.exp(-self.vel_decay_lost * self.dt)
            x_pred_v = x_pred[:, :, 2:] * decay
            x_pred = torch.cat((x_pred[:, :, :2], torch.where(lost[:, None, None], x_pred_v, x_pred[:, :, 2:])), dim=-1)

        # ---- 3. First detection initialization ----------------------------
        fresh = vis & ~self.initialized
        if bool(fresh.any()):
            init_x = torch.cat((y_xy, torch.zeros_like(y_xy)), dim=-1).unsqueeze(1).expand(n, self.M, 4)
            x_pred = torch.where(fresh[:, None, None], init_x, x_pred)
            P_pred = torch.where(
                fresh[:, None, None, None],
                self._prior_P.reshape(1, 1, 4, 4).expand(n, self.M, 4, 4),
                P_pred,
            )
            self.z_hat = torch.where(fresh, y[:, 2].clamp(0.0, 1.0), self.z_hat)
        self.initialized = self.initialized | vis

        # ---- 4. Measurement update (gated strictly on vis & ~fresh) -------
        upd = vis & ~fresh
        S = P_pred[:, :, :2, :2] + self.R.reshape(1, 1, 2, 2)  # (N, M, 2, 2)
        # Analytic 2x2 inverse for speed and numerical stability
        s00 = S[:, :, 0, 0]
        s01 = S[:, :, 0, 1]
        s10 = S[:, :, 1, 0]
        s11 = S[:, :, 1, 1]
        det = (s00 * s11 - s01 * s10).clamp_min(1e-12)
        S_inv = torch.stack(
            (
                torch.stack((s11 / det, -s01 / det), dim=-1),
                torch.stack((-s10 / det, s00 / det), dim=-1),
            ),
            dim=-2,
        )  # (N, M, 2, 2)

        K = torch.einsum("nmdj,nmjk->nmdk", P_pred[:, :, :, :2], S_inv)  # (N, M, 4, 2)
        innov = y_xy.unsqueeze(1) - x_pred[:, :, :2]  # (N, M, 2)
        x_upd = x_pred + torch.einsum("nmdk,nmk->nmd", K, innov)
        P_upd = P_pred - torch.einsum("nmdk,nmkj->nmdj", K, P_pred[:, :, :2, :])
        P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))

        self.x = torch.where(upd[:, None, None], x_upd, x_pred)
        self.P = torch.where(upd[:, None, None, None], P_upd, P_pred)

        # Mode likelihood update when measurement arrives
        if self.M > 1:
            mahal = torch.einsum("nmi,nmij,nmj->nm", innov, S_inv, innov).clamp_max(50.0)
            log_lik = -0.5 * (mahal + torch.log(det) + 2.0 * math.log(2.0 * math.pi))
            log_post = log_lik + torch.log(c)
            log_post = log_post - log_post.max(dim=-1, keepdim=True).values
            mu_upd = torch.softmax(log_post, dim=-1).clamp_min(1e-3)
            mu_upd = mu_upd / mu_upd.sum(dim=-1, keepdim=True)
            mu_fresh = torch.full_like(c, 1.0 / self.M)
            self.mu = torch.where(upd[:, None], mu_upd, torch.where(fresh[:, None], mu_fresh, c))
        else:
            self.mu.fill_(1.0)

        # Track ground-plane z smoothly when visible
        self.z_hat = torch.where(upd, 0.9 * self.z_hat + 0.1 * y[:, 2].clamp(0.0, 1.0), self.z_hat)

        # ---- 5. Moment-matched belief fusion ------------------------------
        self.x_hat = torch.einsum("nm,nmd->nd", self.mu, self.x)
        dx = self.x - self.x_hat.unsqueeze(1)
        self.P_hat = torch.einsum("nm,nmde->nde", self.mu, self.P) + torch.einsum(
            "nm,nmd,nme->nde", self.mu, dx, dx
        )
        self.since_seen = torch.where(vis, torch.zeros_like(self.since_seen), self.since_seen + self.dt)

    @property
    def pos_hat(self) -> torch.Tensor:
        """(N, 3) estimated target world position."""
        return torch.cat((self.x_hat[:, :2], self.z_hat.unsqueeze(-1)), dim=-1)

    @property
    def vel_hat(self) -> torch.Tensor:
        """(N, 3) estimated target world velocity (z_dot = 0)."""
        return torch.cat(
            (self.x_hat[:, 2:4], torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype)),
            dim=-1,
        )

    @property
    def pos_std_xy(self) -> torch.Tensor:
        """(N, 2) position standard deviation along x and y."""
        var = torch.stack((self.P_hat[:, 0, 0], self.P_hat[:, 1, 1]), dim=-1).clamp_min(1e-6)
        return torch.sqrt(var)


# --------------------------------------------------------------------------- #
# Module 2: Visibility- & CBF-Certified Active Viewpoint Prior + SE(3)
# --------------------------------------------------------------------------- #
class IMMVisCBFController(QuadXSE3Baseline):
    """Strong classical baseline (imm_vis_cbf) and BART Module 1+2 prior.

    Combines:
      M1: 3-Mode IMM-KF (or single CV-KF when single_cv=True)
      M2: 13-candidate occlusion-free active viewpoint selection + adaptive
          altitude clearance/footprint expansion + closed-form finite-cylinder
          CBF safety filter + SE(3) geometric tracking.
    """

    name = "imm_vis_cbf"

    def __init__(
        self,
        env,
        occluders=OCCLUDERS,
        use_vis_cbf: bool = True,
        single_cv: bool = False,
        receding_horizon: bool = False,
        w_occ: float = 25.0,
        w_col: float = 35.0,
        w_nom: float = 1.0,
        w_alt: float = 0.6,
        w_tr: float = 0.25,
        z_clear: float = 0.55,
        k_unc_z: float = 0.85,
        r_safe: float = 0.35,
        gamma_cbf: float = 3.0,
        ref_alpha: float = 0.35,
        vel_decay_lost: float = 0.65,
        kx: float = 4.2,
        kv: float = 2.2,
        v_max: float = 3.5,
        sigma_meas: float = POS_NOISE_STD,
        design=None,
    ):
        merged_design = dict(design or {})
        merged_design.setdefault("KX", float(kx))
        merged_design.setdefault("KV", float(kv))
        merged_design.setdefault("V_MAX", float(v_max))
        super().__init__(env, merged_design)
        d, n = self.device, env.num_envs

        self.use_vis_cbf = bool(use_vis_cbf)
        self.receding_horizon = bool(receding_horizon)
        self.w_occ = float(w_occ)
        self.w_col = float(w_col)
        self.w_nom = float(w_nom)
        self.w_alt = float(w_alt)
        self.w_tr = float(w_tr)
        self.z_clear = float(z_clear)
        self.k_unc_z = float(k_unc_z)
        self.r_safe = float(r_safe)
        self.gamma_cbf = float(gamma_cbf)
        self.ref_alpha = float(ref_alpha)

        self.occ_tensor = _occluder_tensors(occluders, d, COMPUTE_DTYPE)
        self.offset = torch.tensor(REF_OFFSET_XY, device=d, dtype=COMPUTE_DTYPE)
        self.home = torch.tensor((0.0, 0.0, ALT_REF), device=d, dtype=COMPUTE_DTYPE)
        self.tan_fov = math.tan(math.radians(FOV_HALF_DEG))

        # Precompute 14 candidate horizontal offsets:
        # 0: nominal (1.5, 0), 1: zenith overhead (0, 0) [unoccludable outside cylinder!],
        # 2..9: outer ring (r=1.5 m), 10..13: inner ring (r=0.5 m)
        angles = torch.linspace(0.0, 2.0 * math.pi, 9, device=d, dtype=COMPUTE_DTYPE)[:-1]
        r_nom = float(self.offset.norm().item())
        zenith = torch.zeros((1, 2), device=d, dtype=COMPUTE_DTYPE)
        ring_outer = torch.stack((r_nom * torch.cos(angles), r_nom * torch.sin(angles)), dim=-1)
        angles4 = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=d, dtype=COMPUTE_DTYPE)
        ring_inner = torch.stack((0.5 * torch.cos(angles4), 0.5 * torch.sin(angles4)), dim=-1)
        self.cand_offsets = torch.cat((self.offset.unsqueeze(0), zenith, ring_outer, ring_inner), dim=0)  # (14, 2)

        self.imm = IMMKFEstimator(
            num_envs=n,
            dt=self.dt,
            device=d,
            sigma_meas=sigma_meas,
            vel_decay_lost=vel_decay_lost,
            single_cv=single_cv,
        )
        self.p_ref_smooth = self.home.unsqueeze(0).repeat(n, 1)
        self.last_p_ref = self.home.unsqueeze(0).repeat(n, 1)
        self.last_base_action = torch.zeros((n, 4), device=d, dtype=torch.float32)

    def set_occluders(self, occluders):
        """Swap static obstacle map (used for E5 OOD layout evaluation)."""
        self.occ_tensor = _occluder_tensors(occluders, self.device, COMPUTE_DTYPE)

    def reset_idx(self, mask: torch.Tensor):
        super().reset_idx(mask)
        self.imm.reset_idx(mask)
        if bool(mask.any()):
            self.p_ref_smooth[mask] = self.home
            self.last_p_ref[mask] = self.home
            self.last_base_action[mask] = 0.0

    def _compute_active_viewpoint(self, p_uav: torch.Tensor):
        """Select collision-free, occlusion-free viewpoint around target belief."""
        n = p_uav.shape[0]
        p_tgt = self.imm.pos_hat  # (N, 3)
        p_nom_xy = p_tgt[:, :2] + self.offset.unsqueeze(0)  # (N, 2)

        if not self.use_vis_cbf:
            p_ref = torch.cat((p_nom_xy, torch.full((n, 1), ALT_REF, device=self.device, dtype=COMPUTE_DTYPE)), dim=-1)
            return p_ref

        # Adaptive altitude: lift above nearby tall cylinders & expand FoV on high uncertainty
        occ_xy = self.occ_tensor[:, :2].unsqueeze(0)  # (1, M, 2)
        occ_r = self.occ_tensor[:, 2].unsqueeze(0)  # (1, M)
        occ_h = self.occ_tensor[:, 3].unsqueeze(0)  # (1, M)

        # Distance from target or UAV to each cylinder
        if self.receding_horizon:
            v_tgt = self.imm.vel_hat
            p_fut_list = [p_tgt + tau * v_tgt for tau in (0.0, 0.5, 1.0)]
            near_cyl = ((p_uav[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r) < 3.0
            for pf in p_fut_list:
                d_pf = (pf[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r
                near_cyl = near_cyl | (d_pf < 5.5)
            max_near_h = torch.where(near_cyl, occ_h, torch.zeros_like(occ_h)).max(dim=-1).values
            z_occ_lift = torch.where(
                max_near_h > 0.5,
                torch.maximum(max_near_h + 1.8, torch.full_like(max_near_h, ALT_REF)),
                torch.full_like(max_near_h, ALT_REF),
            )
            std_norm = self.imm.pos_std_xy.norm(dim=-1)
            z_unc = ALT_REF + self.k_unc_z * (std_norm - 0.20).clamp_min(0.0)
            z_des = torch.maximum(z_occ_lift, z_unc).clamp(ALT_REF, 10.2)
        else:
            d_tgt_occ = (p_tgt[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r  # (N, M)
            d_uav_occ = (p_uav[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r  # (N, M)
            near_cyl = (d_tgt_occ < 3.5) | (d_uav_occ < 2.5)
            max_near_h = torch.where(near_cyl, occ_h, torch.zeros_like(occ_h)).max(dim=-1).values
            z_occ_lift = torch.where(max_near_h > (ALT_REF - 0.5), max_near_h + self.z_clear, torch.full_like(max_near_h, ALT_REF))
            std_norm = self.imm.pos_std_xy.norm(dim=-1)  # (N,)
            z_unc = ALT_REF + self.k_unc_z * (std_norm - 0.25).clamp_min(0.0)
            z_des = torch.maximum(z_occ_lift, z_unc).clamp(ALT_REF, 9.2)

        # Evaluate K=14 candidate positions at z_des
        K = self.cand_offsets.shape[0]
        cand_xy = p_tgt[:, :2].unsqueeze(1) + self.cand_offsets.unsqueeze(0)  # (N, K, 2)
        cand_z = z_des.unsqueeze(1).expand(n, K).unsqueeze(-1)  # (N, K, 1)
        cand_p = torch.cat((cand_xy, cand_z), dim=-1)  # (N, K, 3)

        # Ray occlusion cost from each candidate to target belief (multi-horizon if RH enabled)
        p_tgt_exp = p_tgt.unsqueeze(1).expand(n, K, 3)
        if self.receding_horizon:
            occ_term = torch.zeros((n, K), device=self.device, dtype=COMPUTE_DTYPE)
            for w_h, pf in zip((1.0, 0.65, 0.40), p_fut_list):
                pf_exp = pf.unsqueeze(1).expand(n, K, 3)
                oc, ho, _ = ray_occlusion_cost(cand_p, pf_exp, self.occ_tensor, margin=0.35)
                occ_term = occ_term + w_h * (oc + 2.5 * ho.to(COMPUTE_DTYPE))
        else:
            occ_cost, hard_occ, _ = ray_occlusion_cost(cand_p, p_tgt_exp, self.occ_tensor, margin=0.30)
            occ_term = occ_cost + 2.0 * hard_occ.to(COMPUTE_DTYPE)

        # Solid-cylinder collision proximity cost for each candidate
        _, c_dist = cylinder_closest_surface(cand_p.reshape(-1, 3), self.occ_tensor)
        c_dist = c_dist.reshape(n, K, -1).min(dim=-1).values  # (N, K)
        col_pen = (UAV_COLLISION_RADIUS + self.r_safe + 0.35 - c_dist).clamp_min(0.0)
        col_cost = col_pen * col_pen + 10.0 * (c_dist < (UAV_COLLISION_RADIUS + self.r_safe)).to(COMPUTE_DTYPE)

        # FoV & slant-range feasibility check
        rel = p_tgt_exp - cand_p
        dh = rel[:, :, :2].norm(dim=-1)
        d3 = rel.norm(dim=-1)
        dz = (cand_p[:, :, 2] - p_tgt_exp[:, :, 2]).clamp_min(0.1)
        fov_viol = (dh - 0.85 * dz * self.tan_fov).clamp_min(0.0)
        rng_viol = (SENSOR_RANGE_MIN + 0.5 - d3).clamp_min(0.0) + (d3 - (SENSOR_RANGE_MAX - 0.8)).clamp_min(0.0)

        # Deviation from nominal standoff (or zenith in clutter under RH) & current UAV position
        nom_err2 = ((cand_xy - p_nom_xy.unsqueeze(1)) ** 2).sum(dim=-1)
        if self.receding_horizon:
            in_clutter = (max_near_h > 0.5).unsqueeze(1).to(COMPUTE_DTYPE)
            zen_err2 = ((cand_xy - p_tgt[:, :2].unsqueeze(1)) ** 2).sum(dim=-1)
            pref_term = in_clutter * (1.2 * zen_err2) + (1.0 - in_clutter) * (self.w_nom * nom_err2)
        else:
            pref_term = self.w_nom * nom_err2
        tr_err2 = ((cand_p - p_uav.unsqueeze(1)) ** 2).sum(dim=-1)

        total_cost = (
            self.w_occ * occ_term
            + self.w_col * col_cost
            + 20.0 * (fov_viol + rng_viol)
            + pref_term
            + self.w_tr * tr_err2
        )
        best_idx = total_cost.argmin(dim=-1)  # (N,)
        p_best = cand_p[torch.arange(n, device=self.device), best_idx]  # (N, 3)

        # Low-pass filter reference to prevent step jumps when switching candidates
        self.p_ref_smooth = (1.0 - self.ref_alpha) * self.p_ref_smooth + self.ref_alpha * p_best
        return self.p_ref_smooth

    def _cbf_filter_velocity(self, p_uav: torch.Tensor, v_d: torch.Tensor):
        """Closed-form sequential half-space CBF safety filter for solid cylinders + ground."""
        if not self.use_vis_cbf:
            return v_d
        diff, dist = cylinder_closest_surface(p_uav, self.occ_tensor)  # (N, M, 3), (N, M)
        r_total = UAV_COLLISION_RADIUS + self.r_safe
        h = dist * dist - r_total * r_total  # (N, M)

        v_safe = v_d.clone()
        # Apply sequential projection for each cylinder (M is small, 6..10)
        M = self.occ_tensor.shape[0]
        for i in range(M):
            hi = h[:, i]  # (N,)
            active = hi < 2.0  # activate within ~1.4 m of cylinder surface
            if not bool(active.any()):
                continue
            grad_h = 2.0 * diff[:, i, :]  # (N, 3)
            grad_norm2 = (grad_h * grad_h).sum(dim=-1).clamp_min(1e-8)
            lhs = (grad_h * v_safe).sum(dim=-1) + self.gamma_cbf * hi
            viol = (-lhs).clamp_min(0.0)
            corr = (viol / grad_norm2).unsqueeze(-1) * grad_h
            v_safe = torch.where(active.unsqueeze(-1), v_safe + corr, v_safe)

        # Ground-clearance CBF: z >= 1.2 m
        h_gnd = p_uav[:, 2] - 1.2
        vz_min = -self.gamma_cbf * h_gnd
        v_safe[:, 2] = torch.maximum(v_safe[:, 2], vz_min)

        # Re-enforce speed cap
        v_max = self._gain("V_MAX")[:, None]
        v_safe = v_safe * (v_max / v_safe.norm(dim=-1, keepdim=True).clamp_min(v_max))
        return v_safe

    def _track_with_cbf(self, reference: torch.Tensor, obs, v_ff: torch.Tensor, dv_res: torch.Tensor = None, dt_res: torch.Tensor = None):
        """SE(3) tracking with CBF-certified velocity setpoint.

        Optional belief-conditioned residuals:
          - dv_res: (N, 3) desired world-velocity shift applied BEFORE the
            Cylinder CBF filter so Proposition 1 certifies the composite policy.
          - dt_res: (N,) bounded collective throttle trim for thrust/mass DR.
        """
        o = _vec(obs).to(COMPUTE_DTYPE)
        wb, q, vb, p = o[:, :3], o[:, 3:7], o[:, 7:10], o[:, 10:13]
        from algorithms.baselines.baselines import _quat_to_R, _vee

        R = _quat_to_R(q)
        b3 = R[:, :, 2]
        v_w = torch.einsum("nij,nj->ni", R, vb)
        e_x = p - reference

        v_d = -self._gain("KX")[:, None] / self._gain("KV")[:, None] * e_x + v_ff
        if dv_res is not None:
            v_d = v_d + dv_res.to(device=v_d.device, dtype=v_d.dtype)
        v_max = self._gain("V_MAX")[:, None]
        v_d = v_d * (v_max / v_d.norm(dim=-1, keepdim=True).clamp_min(v_max))
        v_d = self._cbf_filter_velocity(p, v_d)
        e_v = v_w - v_d

        F_des = self.MASS * (self.G * self.e3 - self._gain("KV")[:, None] * e_v)
        f_raw = (F_des * b3).sum(-1) + self.trim
        near = e_x.norm(dim=-1) < 0.5
        trim_dot = -self._gain("KI_POS") * (e_x * b3).sum(-1) * near.to(COMPUTE_DTYPE)
        trim_dot = torch.where(f_raw > self.f_max, trim_dot.clamp_max(0.0), trim_dot)
        trim_dot = torch.where(f_raw < self.f_min, trim_dot.clamp_min(0.0), trim_dot)
        self.trim += trim_dot * self.dt
        i_max = self._gain("I_MAX")
        self.trim = self._clamp(self.trim, -i_max, i_max)
        f = f_raw.clamp(self.f_min, self.f_max)

        n2 = F_des.norm(dim=-1)
        b3_d = torch.where((n2 > 1e-6)[:, None], F_des / n2[:, None].clamp_min(1e-6), b3)
        e2 = torch.tensor((0.0, 1.0, 0.0), device=o.device, dtype=COMPUTE_DTYPE).expand_as(b3_d)
        b1 = self.e1 - (self.e1 * b3_d).sum(-1, keepdim=True) * b3_d
        b1 = torch.where(
            (b1 * b1).sum(-1, keepdim=True) < 1e-8,
            e2 - (e2 * b3_d).sum(-1, keepdim=True) * b3_d,
            b1,
        )
        b1 = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        Rd = torch.stack((b1, torch.linalg.cross(b3_d, b1, dim=-1), b3_d), -1)
        e_R = _vee(Rd.transpose(-1, -2) @ R - R.transpose(-1, -2) @ Rd)
        M = (
            -self._gain("KR")[:, None] * e_R
            - self._gain("KOM")[:, None] * wb
            + torch.linalg.cross(wb, self.J * wb, dim=-1)
        )

        t = (
            f[:, None] * 0.25
            + M[:, :2] @ (self.rotor_xy / (4.0 * self.ARM)).T
            + M[:, 2:3] * (self.mixer_t[:, 2:3] / (4.0 * self.KM_KF)).T
        )
        t = t.clamp(self.t_min, self.t_max)
        pwm = torch.sqrt(4.0 * t / self.TOTAL_THRUST) / self.PWM_GAIN
        thr_raw = pwm.mean(-1)
        if dt_res is not None:
            thr_raw = thr_raw + dt_res.to(device=thr_raw.device, dtype=thr_raw.dtype)
        thr = thr_raw.clamp(0.0, self.THR_MAX)
        diff = pwm - pwm.mean(-1).clamp(0.0, self.THR_MAX)[:, None]
        tau = diff @ self.mixer_t * 0.25
        w_cmd = (wb + tau / self.kp).clamp(-math.pi, math.pi)
        return (
            torch.cat((w_cmd / math.pi, (thr / self.THR_MAX * 2.0 - 1.0)[:, None]), -1)
            .clamp(-1.0, 1.0)
            .to(torch.float32)
        )

    def update_belief(self, obs):
        """Run M1 (IMM-KF) + M2 active viewpoint computation from 25-D public obs."""
        o = _vec(obs).to(COMPUTE_DTYPE)
        p = o[:, 10:13]
        rel = o[:, 21:24]
        vis = o[:, 24] > 0.5

        self.imm.step(p, rel, vis)
        p_ref = self._compute_active_viewpoint(p)
        p_ref = torch.where(self.imm.initialized.unsqueeze(-1), p_ref, self.home.unsqueeze(0).expand_as(p_ref))
        self.last_p_ref = p_ref

        v_ff = torch.where(
            self.imm.initialized.unsqueeze(-1),
            self.imm.vel_hat,
            torch.zeros_like(p),
        )
        self._last_v_ff = v_ff
        return p_ref, v_ff

    def compute_action_from_belief(self, obs, dp_res: torch.Tensor = None, dt_res: torch.Tensor = None):
        """Run M2 CBF-shielded SE(3) tracking using already-updated belief.

        dp_res: (N, 3) active viewpoint shift added to p_ref (z clamped to [4.0, 9.5] m)
                BEFORE the Cylinder CBF safety filter.
        dt_res: (N,) bounded collective thrust trim for thrust/mass DR.
        """
        p_ref = self.last_p_ref
        if dp_res is not None:
            p_ref = p_ref + dp_res.to(device=p_ref.device, dtype=p_ref.dtype)
            p_ref = torch.cat((p_ref[:, :2], p_ref[:, 2:3].clamp(4.0, 9.5)), dim=-1)
        act = self._track_with_cbf(p_ref, obs, self._last_v_ff, dv_res=None, dt_res=dt_res)
        self.last_base_action = act
        return act

    def update_belief_and_action(self, obs):
        """Run M1 (IMM-KF) + M2 (Visibility/CBF + SE(3)) strictly from 25-D public obs."""
        self.update_belief(obs)
        return self.compute_action_from_belief(obs)

    def actions(self, obs):
        return self.update_belief_and_action(obs)

    def build_belief_features(self, obs, include_uncertainty: bool = True) -> torch.Tensor:
        """Construct strictly-public belief + local occlusion/obstacle feature vector.

        Returns:
            (N, 44) float32 tensor if include_uncertainty=True, else (N, 38).
        """
        o = _vec(obs).to(COMPUTE_DTYPE)
        p = o[:, 10:13]
        p_tgt = self.imm.pos_hat
        rel_hat = p_tgt - p  # (N, 3)
        vel_hat = self.imm.vel_hat  # (N, 3)

        # Local obstacle geometry from UAV position p (purely public map + own state)
        occ_xy = self.occ_tensor[:, :2].unsqueeze(0)  # (1, M, 2)
        occ_r = self.occ_tensor[:, 2].unsqueeze(0)
        occ_h = self.occ_tensor[:, 3].unsqueeze(0)
        dxy_vec = occ_xy - p[:, :2].unsqueeze(1)  # (N, M, 2)
        dxy = dxy_vec.norm(dim=-1)  # (N, M)
        signed_clear = dxy - occ_r  # (N, M)
        near_idx = signed_clear.argmin(dim=-1)  # (N,)
        ar = torch.arange(p.shape[0], device=self.device)
        near_vec = dxy_vec[ar, near_idx] / dxy[ar, near_idx].clamp_min(1e-6).unsqueeze(-1)  # (N, 2) unit dir
        near_clear = signed_clear[ar, near_idx].clamp(-2.0, 10.0).unsqueeze(-1) / 5.0  # (N, 1)
        near_z_clear = (p[:, 2] - occ_h[0, near_idx]).clamp(-5.0, 5.0).unsqueeze(-1) / 5.0  # (N, 1)

        # LoS occlusion margin along current (p, p_tgt_hat)
        occ_cost, hard_occ, ray_clear = ray_occlusion_cost(p, p_tgt, self.occ_tensor, margin=0.25)
        los_flag = hard_occ.to(COMPUTE_DTYPE).unsqueeze(-1)
        los_margin = ray_clear.clamp(-2.0, 5.0).unsqueeze(-1) / 5.0

        # Normalized FoV radial ratio
        dz = (p[:, 2] - p_tgt[:, 2]).clamp_min(0.5)
        fov_ratio = (rel_hat[:, :2].norm(dim=-1) / (dz * self.tan_fov)).clamp(0.0, 3.0).unsqueeze(-1)

        geom_feats = torch.cat(
            (near_vec, near_clear, near_z_clear, los_flag, los_margin, fov_ratio), dim=-1
        )  # 7-D

        if include_uncertainty:
            log_std = torch.log(self.imm.pos_std_xy.clamp(0.05, 10.0))  # 2-D
            if self.imm.M == 3:
                mu = self.imm.mu  # 3-D
            else:
                mu = torch.cat(
                    (
                        torch.zeros((p.shape[0], 1), device=self.device, dtype=COMPUTE_DTYPE),
                        torch.ones((p.shape[0], 1), device=self.device, dtype=COMPUTE_DTYPE),
                        torch.zeros((p.shape[0], 1), device=self.device, dtype=COMPUTE_DTYPE),
                    ),
                    dim=-1,
                )
            lost_age = (self.imm.since_seen / 3.0).clamp(0.0, 1.0).unsqueeze(-1)  # 1-D
            feats = torch.cat((o, rel_hat / 5.0, vel_hat / 2.0, log_std, mu, lost_age, geom_feats), dim=-1)
        else:
            feats = torch.cat((o, rel_hat / 5.0, vel_hat / 2.0, geom_feats), dim=-1)

        return feats.to(torch.float32)


# --------------------------------------------------------------------------- #
# Module 3: BART Environment Wrapper (for rsl_rl PPO training & evaluation)
# --------------------------------------------------------------------------- #
class BARTEnvWrapper:
    """Wraps QuadXTrackEnv with BART's M1 (IMM-KF) + M2 (Visibility/CBF prior)
    and exposes belief-augmented observations + CBF-shielded residual actions
    to rsl_rl PPO:
      - actions[:, :3] -> 3-D active velocity shift (vx, vy, vz) injected BEFORE
        the Cylinder CBF safety filter (preserving Proposition 1 invariance!)
      - actions[:, 3]  -> bounded collective thrust trim for thrust/mass DR.
    """

    def __init__(
        self,
        env,
        alpha_res: float = 0.35,
        use_vis_cbf: bool = True,
        single_cv: bool = False,
        include_uncertainty: bool = True,
        prior_kwargs: dict = None,
        dp_scale: tuple = (2.0, 2.0, 1.8),
        vis_shaping: bool = False,
        receding_horizon: bool = False,
    ):
        self.env = env
        self.alpha_res = float(alpha_res)
        self.include_uncertainty = bool(include_uncertainty)
        self.dp_scale = tuple(float(x) for x in dp_scale)
        self.vis_shaping = bool(vis_shaping)
        kw = dict(prior_kwargs or {})
        kw.update(use_vis_cbf=use_vis_cbf, single_cv=single_cv, receding_horizon=receding_horizon)
        self.prior = IMMVisCBFController(env, **kw)
        self.prior.reset_idx(torch.ones(env.num_envs, device=env.device, dtype=torch.bool))
        self._raw_td = None
        self._obs_td = None
        self._refresh_from_raw(env.get_observations())

    def _refresh_from_raw(self, raw_td: TensorDict):
        with torch.no_grad():
            self._raw_td = raw_td
            self.prior.update_belief(raw_td)
            aug = self.prior.build_belief_features(raw_td, include_uncertainty=self.include_uncertainty)
            self._obs_td = TensorDict({"policy": aug}, batch_size=[self.env.num_envs], device=self.env.device)

    def get_observations(self):
        return self._obs_td

    def step(self, actions: torch.Tensor):
        delta = actions.to(device=self.env.device, dtype=COMPUTE_DTYPE).clamp(-1.0, 1.0)
        # 3-D belief-conditioned active viewpoint shift (upstream of CBF!)
        dp_scale = torch.tensor(self.dp_scale, device=self.env.device, dtype=COMPUTE_DTYPE)
        dp_res = delta[:, :3] * dp_scale
        # Bounded collective thrust trim for +/-20% thrust & +/-15% mass DR
        dt_res = delta[:, 3] * 0.14
        with torch.no_grad():
            composite = self.prior.compute_action_from_belief(self._raw_td, dp_res=dp_res, dt_res=dt_res)
        raw_td, rew, term, trunc, extras = self.env.step(composite)
        if self.vis_shaping:
            # Strictly public visibility flag y_t in raw_td["policy"][:, 24] (zero target truth!)
            vis_pub = raw_td["policy"][:, 24].to(rew.dtype)
            rew = rew + 1.5 * vis_pub - 0.5 * (1.0 - vis_pub)
        done = term | trunc
        if bool(done.any()):
            self.prior.reset_idx(done)
        self._refresh_from_raw(raw_td)
        return self._obs_td, rew, term, trunc, extras

    def reset(self):
        self.env.reset()
        self.prior.reset_idx(torch.ones(self.env.num_envs, device=self.env.device, dtype=torch.bool))
        self._refresh_from_raw(self.env.get_observations())
        return self._obs_td

    def reset_idx(self, mask):
        self.env.reset_idx(mask)
        self.prior.reset_idx(mask)
        self._refresh_from_raw(self.env.get_observations())

    def __getattr__(self, name):
        return getattr(self.env, name)
