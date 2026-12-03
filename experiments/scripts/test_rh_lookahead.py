"""Val-101 verification of Lead-Zenith Receding-Horizon Visibility + CBF (M2-RH v2)."""

import json
import sys
from pathlib import Path
import torch

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parents[4] / "aerospace-rl-benchmark"))

from bart_core import (
    ALT_REF, COMPUTE_DTYPE, IMMVisCBFController, SENSOR_RANGE_MAX, SENSOR_RANGE_MIN,
    UAV_COLLISION_RADIUS, cylinder_closest_surface, ray_occlusion_cost,
)
from environments.common.plant import TensorRandom
from environments.multirotor import QuadXTrackEnv
import run_eval_suite as res


class RHVisCBFController(IMMVisCBFController):
    """M2-RH: Receding-Horizon Visibility Lookahead + Lead-Zenith Shadow Elevation."""

    def __init__(self, env, lookahead_s=(0.0, 0.5, 1.0), near_radius=7.5, z_shadow_clear=3.0, z_max=10.6, lead_s=0.35, **kwargs):
        super().__init__(env, single_cv=True, **kwargs)
        self.lookahead_s = tuple(lookahead_s)
        self.near_radius = float(near_radius)
        self.z_shadow_clear = float(z_shadow_clear)
        self.z_max = float(z_max)
        self.lead_s = float(lead_s)

    def _compute_active_viewpoint(self, p_uav: torch.Tensor) -> torch.Tensor:
        n = p_uav.shape[0]
        p_tgt = self.imm.pos_hat
        v_tgt = self.imm.vel_hat
        p_lead = p_tgt + self.lead_s * v_tgt
        p_nom_xy = p_tgt[:, :2] + self.cand_offsets[0].unsqueeze(0)

        occ_xy = self.occ_tensor[:, :2].unsqueeze(0)
        occ_r = self.occ_tensor[:, 2].unsqueeze(0)
        occ_h = self.occ_tensor[:, 3].unsqueeze(0)

        p_fut_list = [p_tgt + tau * v_tgt for tau in self.lookahead_s]

        near_cyl = ((p_uav[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r) < 4.0
        for pf in p_fut_list:
            d_pf = (pf[:, :2].unsqueeze(1) - occ_xy).norm(dim=-1) - occ_r
            near_cyl = near_cyl | (d_pf < self.near_radius)

        max_near_h = torch.where(near_cyl, occ_h, torch.zeros_like(occ_h)).max(dim=-1).values
        z_occ_lift = torch.where(
            max_near_h > 0.5,
            torch.maximum(max_near_h + self.z_shadow_clear, torch.full_like(max_near_h, ALT_REF)),
            torch.full_like(max_near_h, ALT_REF),
        )

        std_norm = self.imm.pos_std_xy.norm(dim=-1)
        z_unc = ALT_REF + self.k_unc_z * (std_norm - 0.15).clamp_min(0.0)
        z_des = torch.maximum(z_occ_lift, z_unc).clamp(ALT_REF, self.z_max)

        K = self.cand_offsets.shape[0]
        cand_xy = p_lead[:, :2].unsqueeze(1) + self.cand_offsets.unsqueeze(0)
        cand_z = z_des.unsqueeze(1).expand(n, K).unsqueeze(-1)
        cand_p = torch.cat((cand_xy, cand_z), dim=-1)

        occ_weights = (1.0, 0.70, 0.45)[: len(p_fut_list)]
        occ_total = torch.zeros((n, K), device=self.device, dtype=COMPUTE_DTYPE)
        for w_h, pf in zip(occ_weights, p_fut_list):
            pf_exp = pf.unsqueeze(1).expand(n, K, 3)
            oc, ho, _ = ray_occlusion_cost(cand_p, pf_exp, self.occ_tensor, margin=0.35)
            occ_total = occ_total + w_h * (oc + 2.5 * ho.to(COMPUTE_DTYPE))

        _, c_dist = cylinder_closest_surface(cand_p.reshape(-1, 3), self.occ_tensor)
        c_dist = c_dist.reshape(n, K, -1).min(dim=-1).values
        col_pen = (UAV_COLLISION_RADIUS + self.r_safe + 0.40 - c_dist).clamp_min(0.0)
        col_cost = col_pen * col_pen + 10.0 * (c_dist < (UAV_COLLISION_RADIUS + self.r_safe)).to(COMPUTE_DTYPE)

        p_tgt_exp = p_tgt.unsqueeze(1).expand(n, K, 3)
        rel = p_tgt_exp - cand_p
        dh = rel[:, :, :2].norm(dim=-1)
        d3 = rel.norm(dim=-1)
        dz = (cand_p[:, :, 2] - p_tgt_exp[:, :, 2]).clamp_min(0.1)
        fov_viol = (dh - 0.85 * dz * self.tan_fov).clamp_min(0.0)
        rng_viol = (SENSOR_RANGE_MIN + 0.5 - d3).clamp_min(0.0) + (d3 - (SENSOR_RANGE_MAX - 0.5)).clamp_min(0.0)

        in_clutter = (max_near_h > 0.5).unsqueeze(1).to(COMPUTE_DTYPE)
        zen_err2 = ((cand_xy - p_lead[:, :2].unsqueeze(1)) ** 2).sum(dim=-1)
        nom_err2 = ((cand_xy - p_nom_xy.unsqueeze(1)) ** 2).sum(dim=-1)
        pref_err2 = in_clutter * (2.5 * zen_err2) + (1.0 - in_clutter) * (self.w_nom * nom_err2)
        tr_err2 = ((cand_p - p_uav.unsqueeze(1)) ** 2).sum(dim=-1)

        total_cost = (
            self.w_occ * occ_total
            + self.w_col * col_cost
            + 20.0 * (fov_viol + rng_viol)
            + pref_err2
            + 0.08 * tr_err2
        )
        best_idx = total_cost.argmin(dim=-1)
        p_best = cand_p[torch.arange(n, device=self.device), best_idx]
        self.p_ref_smooth = 0.35 * self.p_ref_smooth + 0.65 * p_best
        return self.p_ref_smooth


def run_val(stress, label):
    prior_kwargs = json.loads(Path("papers/quadx_track/experiments/results/E1_TUNING/imm_vis_cbf_tuning.json").read_text())["selected"]
    env = QuadXTrackEnv(num_envs=128, backend="gpu", seed=101, domain_randomize=True)
    _, cur_occ = res._configure_stress(env, stress, 101)
    ctrl = RHVisCBFController(env, **prior_kwargs)
    ctrl.set_occluders(cur_occ)
    torch.manual_seed(101)
    env._seed = 101
    env._dr_counter = 0
    env.plant.rng = TensorRandom(128, env.device, 101)
    env.sensor_rng = TensorRandom(128, env.device, 101 + 7919)
    env.reset()
    ctrl.reset_idx(torch.ones(128, device=env.device, dtype=torch.bool))
    obs = env.get_observations()
    ep0 = float(env.completed_episodes.sum().item())
    suc0 = float(env.completed_successes.sum().item())
    m0 = {k: v.clone() for k, v in env.completed_metrics.items()}
    with torch.no_grad():
        for _ in range(1205):
            obs, _, term, trunc, _ = env.step(ctrl.actions(obs))
            ctrl.reset_idx(term | trunc)
            if float(env.completed_episodes.sum().item()) - ep0 >= 128:
                break
    ep = max(float(env.completed_episodes.sum().item()) - ep0, 1.0)
    suc = (float(env.completed_successes.sum().item()) - suc0) / ep
    dm = {k: float((env.completed_metrics[k] - m0[k]).sum().item()) / ep for k in m0}
    print(
        f"[VAL-101 v2 {label:10s}] succ={suc*100:5.1f}% vis={dm['visible_fraction']*100:5.1f}% "
        f"maxD={dm['max_dropout_seconds']:.2f}s err={dm['track_error']:.2f}m "
        f"coll={dm['collisions']*100:4.1f}% occ={dm['occlusion_steps']:.1f} fov={dm['fov_loss_steps']:.1f}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    run_val("none", "dr_occ_6")
    run_val("ood_9cyl", "ood_9cyl")
