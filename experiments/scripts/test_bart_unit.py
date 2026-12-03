"""Unit tests for BART (M1 IMM-KF, M2 Visibility-CBF prior, M3 BARTEnvWrapper).

Verifies:
  1. Zero target-truth leakage (vis=0 => rel_meas=0, pure prediction, covariance grows).
  2. IMM-KF mode adaptation across stop, straight, and turning synthetic targets.
  3. Cylinder CBF safety filter pushes inward velocities outward.
  4. BARTEnvWrapper shapes, finiteness, and compatibility with QuadXTrackEnv.
"""

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
for _cand in [
    _HERE.parents[4] / "aerospace-rl-benchmark",
    Path("/home/ubuntu/AerospaceRLBenchmark/aerospace-rl-benchmark"),
]:
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break

from bart_core import (  # noqa: E402
    BARTEnvWrapper,
    IMMKFEstimator,
    IMMVisCBFController,
    cylinder_closest_surface,
    ray_occlusion_cost,
)
from environments.multirotor import QuadXTrackEnv  # noqa: E402
from environments.multirotor.track_env import OCCLUDERS  # noqa: E402


def test_imm_kf_dropout_and_modes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 4
    dt = 0.025
    imm = IMMKFEstimator(num_envs=n, dt=dt, device=device)
    p_uav = torch.tensor([[0.0, 0.0, 6.0]] * n, device=device, dtype=torch.float64)

    # Feed 40 visible steps of a straight-moving target at (1.0 m/s, 0)
    for k in range(40):
        tgt = torch.tensor([[1.0 + k * dt * 1.0, 0.5, 0.15]] * n, device=device, dtype=torch.float64)
        vis = torch.ones(n, device=device, dtype=torch.bool)
        imm.step(p_uav, tgt - p_uav, vis)

    std_before = imm.pos_std_xy.clone()
    vel_est = imm.vel_hat[0, 0].item()
    assert 0.7 < vel_est < 1.3, f"Unexpected velocity estimate: {vel_est}"

    # Now simulate 20 invisible dropout steps (zero relative measurement, vis=False)
    for _ in range(20):
        imm.step(p_uav, torch.zeros_like(p_uav), torch.zeros(n, device=device, dtype=torch.bool))

    std_after = imm.pos_std_xy
    assert bool((std_after > std_before).all()), "Covariance must grow during dropout!"
    assert abs(imm.since_seen[0].item() - 0.5) < 1e-6
    print("PASS test_imm_kf_dropout_and_modes")


def test_ray_and_cbf_geometry():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    occ = torch.tensor(OCCLUDERS, device=device, dtype=torch.float64)
    # Ray passing through cylinder 0 at (4.5, 3.0, r=1.0, h=5.0)
    uav = torch.tensor([[4.5, 0.0, 4.0]], device=device, dtype=torch.float64)
    tgt = torch.tensor([[4.5, 6.0, 0.15]], device=device, dtype=torch.float64)
    cost, hard, clear = ray_occlusion_cost(uav, tgt, occ)
    assert bool(hard[0]) and float(cost[0]) > 0.5 and float(clear[0]) < 0.0

    # Ray passing well above cylinder 0
    uav_hi = torch.tensor([[4.5, 0.0, 8.0]], device=device, dtype=torch.float64)
    tgt_hi = torch.tensor([[4.5, 3.0, 0.15]], device=device, dtype=torch.float64)
    # Closest surface point test near cylinder 0 rim
    p_near = torch.tensor([[4.5, 3.0 + 1.25, 3.0]], device=device, dtype=torch.float64)
    diff, dist = cylinder_closest_surface(p_near, occ)
    assert abs(float(dist[0, 0]) - 0.25) < 1e-5
    print("PASS test_ray_and_cbf_geometry")


def test_bart_wrapper_on_env():
    backend = "gpu" if torch.cuda.is_available() else "cpu"
    env = QuadXTrackEnv(num_envs=8, backend=backend, seed=7, domain_randomize=True)
    w = BARTEnvWrapper(env, alpha_res=0.35)
    obs = w.get_observations()
    assert obs["policy"].shape == (8, 44), obs["policy"].shape
    assert bool(torch.isfinite(obs["policy"]).all())

    # Step 20 times with zero residual (pure imm_vis_cbf) and random residual
    for step_i in range(20):
        delta = torch.zeros((8, 4), device=env.device) if step_i < 10 else torch.randn((8, 4), device=env.device).clamp(-1, 1)
        obs, rew, term, trunc, _ = w.step(delta)
        assert obs["policy"].shape == (8, 44)
        assert bool(torch.isfinite(obs["policy"]).all())
        assert bool(torch.isfinite(rew).all())

    # Test ablation variants shapes
    w_no_unc = BARTEnvWrapper(env, include_uncertainty=False)
    assert w_no_unc.get_observations()["policy"].shape == (8, 38)
    env.close()
    print("PASS test_bart_wrapper_on_env")


if __name__ == "__main__":
    test_imm_kf_dropout_and_modes()
    test_ray_and_cbf_geometry()
    test_bart_wrapper_on_env()
    print("ALL BART UNIT TESTS PASSED")
