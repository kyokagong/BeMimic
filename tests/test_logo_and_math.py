"""Unit tests for LOGO Riemannian LogMap, posture-gated ref_skip, mirror symmetry, and Muon."""

from __future__ import annotations

import math

import torch

from bemimic.algo.optimizers import Muon
from bemimic.config.presets import make_base_2gpu_config
from bemimic.models.actor import DualBranchActor
from bemimic.models.blocks import project_to_sphere
from bemimic.utils.math3d import mirror_g1_joints, spherical_log_map, tilt_angle_from_gravity


def test_logo_spherical_log_map_tangent_and_smooth_gradients() -> None:
    r = 16.0
    z_a = project_to_sphere(torch.randn(16, 256), radius=r)
    z_t = project_to_sphere(torch.randn(16, 256), radius=r).requires_grad_(True)
    m = spherical_log_map(z_a, z_t, radius=r)
    # Tangent vector must be orthogonal to anchor z_a: <m, z_a> == 0
    dot = (m * z_a).sum(dim=-1)
    assert torch.allclose(dot, torch.zeros_like(dot), atol=1e-3)
    # Identical points must produce zero tangent vector with finite gradients
    z_same = z_a.clone().detach().requires_grad_(True)
    m_zero = spherical_log_map(z_a, z_same, radius=r)
    assert torch.allclose(m_zero, torch.zeros_like(m_zero), atol=1e-4)
    m_zero.pow(2).sum().backward()
    assert torch.isfinite(z_same.grad).all()


def test_gated_ref_skip_releases_on_fall() -> None:
    cfg = make_base_2gpu_config()
    actor = DualBranchActor(cfg.model)
    upright_g = torch.tensor([[0.0, 0.0, -1.0]])
    fallen_g = torch.tensor([[1.0, 0.0, 0.0]])  # 90 deg lying on ground
    g_up = actor.compute_skip_gate(tilt_angle_from_gravity(upright_g))
    g_fall = actor.compute_skip_gate(tilt_angle_from_gravity(fallen_g))
    assert float(g_up.item()) > 0.99
    assert float(g_fall.item()) < math.exp(-(math.pi / 2) ** 2 / 0.25) + 1e-4
    assert float(g_fall.item()) < 0.01  # Freed for autonomous ground get-up!


def test_g1_mirror_involution() -> None:
    q = torch.randn(8, 29)
    q_mm = mirror_g1_joints(mirror_g1_joints(q))
    assert torch.allclose(q, q_mm, atol=1e-6)


def test_muon_step_finite_and_updates_weights() -> None:
    layer = torch.nn.Linear(64, 32)
    w_before = layer.weight.detach().clone()
    opt = Muon(layer.parameters(), lr=1e-2, weight_decay=0.1)
    loss = layer(torch.randn(8, 64)).pow(2).mean()
    loss.backward()
    opt.step()
    assert torch.isfinite(layer.weight).all()
    assert not torch.allclose(layer.weight, w_before)
