"""Verify exact M1-M10 tensor shapes and parameter parity with docs/design/index.html."""

from __future__ import annotations

import torch

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.presets import make_base_2gpu_config, make_large_2gpu_config
from bemimic.models import BeMimicSystem


def test_base_and_large_parameter_counts() -> None:
    base_cfg = make_base_2gpu_config()
    base_sys = BeMimicSystem(base_cfg.model)
    rep = base_sys.parameter_report()
    ema = ThreeWayEMA(base_sys, base_cfg.optim)

    # Plan A (v10) Base targets (docs/design/planA.html Section 2):
    # deploy ~7.99M (+512), train ~28.61M (+2.95M: 2x WM + Hadamard Psi_xi), EMA ~20.75M
    assert 7.8e6 <= rep["deploy_total"] <= 8.2e6, f"Base deploy params out of range: {rep}"
    assert 28.0e6 <= rep["train_total"] <= 29.2e6, f"Base train params out of range: {rep}"
    assert 20.2e6 <= ema.parameter_count() <= 21.5e6, f"Base EMA params out of range: {ema.parameter_count()}"

    large_cfg = make_large_2gpu_config()
    large_sys = BeMimicSystem(large_cfg.model)
    lrep = large_sys.parameter_report()
    # Plan A (v10) Large targets: deploy ~38.59M, train ~133.63M
    assert 38.0e6 <= lrep["deploy_total"] <= 39.2e6, f"Large deploy params out of range: {lrep}"
    assert 132.0e6 <= lrep["train_total"] <= 135.5e6, f"Large train params out of range: {lrep}"


def test_all_10_modules_forward_shapes() -> None:
    cfg = make_base_2gpu_config()
    sys_net = BeMimicSystem(cfg.model)
    B = 4
    m = cfg.model

    depth = torch.rand(B, m.depth_frames, m.depth_height, m.depth_width)
    lidar = torch.randn(B, m.lidar_dim)
    o_t = torch.randn(B, m.proprio_step_dim)
    o_hist = torch.randn(B, m.proprio_hist_dim)
    s_inter = torch.randn(B, m.inter_dim)
    x_ref = torch.randn(B, m.task_ref_dim)
    x_wm = torch.randn(B, m.wm_state_dim)
    e_err = torch.randn(B, m.err_bypass_dim)
    e_tilt = torch.zeros(B)
    q_skip = torch.randn(B, m.num_joints)
    m_t = torch.randn(B, m.height_grid_dim)
    v_sim = torch.randn(B, 3)
    xi = torch.randn(B, m.phys_ctx_dim)
    rho = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).expand(B, 4)

    # M1
    h_env, v_hat, z_tilde = sys_net.m1_perc(depth, lidar, o_t, s_inter)
    assert h_env.shape == (B, 128) and v_hat.shape == (B, 3) and z_tilde.shape == (B, 256)
    assert torch.allclose(z_tilde.norm(dim=-1), torch.full((B,), 16.0), atol=1e-4)

    # M2 + LOGO
    z_loc = sys_net.m2_task(x_ref)
    z_gol = sys_net.m2_task(x_ref + 0.1)
    assert torch.allclose(z_loc.norm(dim=-1), torch.full((B,), 16.0), atol=1e-4)
    m_loc, m_gol = sys_net.m2_task.compute_logo_pair(z_tilde, z_loc, z_gol, use_logo=True)
    assert m_loc.shape == (B, 256) and m_gol.shape == (B, 256)

    # M3
    a_t = sys_net.m3_actor(o_hist, h_env, v_hat, s_inter, o_t, m_loc, m_gol, e_err, e_tilt, q_skip)
    assert a_t.shape == (B, 29)

    # M4
    x_next, d_logit, rho_next = sys_net.m4_wm.step(x_wm, a_t, a_t, m_t, xi, rho=rho)
    assert x_next.shape == (B, 182) and d_logit.shape == (B,) and rho_next is not None and rho_next.shape == (B, 4)

    # M5
    h_priv = sys_net.m5_priv(m_t, v_sim, xi)
    assert h_priv.shape == (B, 128)

    # M6 & M7
    q_bfm = sys_net.m6_succ.pessimistic_q(z_loc, z_gol, h_priv, z_gol, gamma=0.98)
    assert q_bfm.shape == (B,)
    w_pred, r_pred = sys_net.m7_readout(z_loc)
    assert w_pred.shape == (B, 30) and r_pred.shape == (B, 4)

    # M8, M9, M10
    d_out = sys_net.m8_disc(x_wm, z_loc)
    q_cpr = sys_net.m9_q_cpr.pessimistic_q(x_wm, h_priv, a_t, z_gol)
    q_aux = sys_net.m10_q_aux.pessimistic_q(x_wm, h_priv, a_t, z_gol)
    assert d_out.shape == (B,) and q_cpr.shape == (B,) and q_aux.shape == (B,)

    # Plan C: normalized BFM potential in [0, 1] + EMAGradNormPCGrad conflicting-gradient removal
    from bemimic.algo.pcgrad import EMAGradNormPCGrad

    tau = torch.full((B, 1), 1.0)
    phi = sys_net.m6_succ.normalized_potential(z_loc, h_priv, z_gol, tau_cmd=tau)
    assert phi.shape == (B,) and float(phi.min()) >= 0.0 and float(phi.max()) <= 1.0

    p = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    l1 = p[0] * 10.0  # g1 = [10, 0]
    l2 = -p[0] + p[1]  # g2 = [-1, 1] -> angle 135 deg, 7x norm gap!
    pcg = EMAGradNormPCGrad(num_groups=2)
    diag = pcg.backward_and_merge([l1, l2], [p], shared_graph=True)
    assert diag["diag/cos_g0_g1"] < -0.5 and diag["diag/pcgrad_triggered"] == 1.0
    assert p.grad is not None and torch.isfinite(p.grad).all()
    # Projected merged grad must have non-negative dot product with BOTH original directions!
    assert float(torch.dot(p.grad, torch.tensor([1.0, 0.0]))) >= -1e-6
    assert float(torch.dot(p.grad, torch.tensor([-1.0, 1.0]))) >= -1e-6


def test_plan_a_metric_hadamard_and_steve() -> None:
    """Verify Plan A / Plan A-Turbo Theorems, Action-Hadamard Q_Psi n-step TD, Sobolev M2, and Strided STEVE."""
    from bemimic.algo.optimizers import Muon
    from bemimic.algo.plan_a import (
        MetricAlignedEncoderLoss,
        STEVEUnifiedActorObjective,
        SobolevMetricEncoderLoss,
        StridedSTEVETurboObjective,
        compute_physical_kernel_187,
        spherical_reward,
    )
    from bemimic.models import ActionConditionedHadamardQSuccessor, WorldModelEnsemble

    cfg = make_base_2gpu_config()
    sys_net = BeMimicSystem(cfg.model)
    assert isinstance(sys_net.m4_wm, WorldModelEnsemble) and len(sys_net.m4_wm) == 2
    assert isinstance(sys_net.m6_succ, ActionConditionedHadamardQSuccessor)

    B, H = 8, 6
    x_a = torch.randn(B, 187)
    x_b = x_a + 0.1 * torch.randn(B, 187)
    x_a[:, 178] = 0.0
    x_b[:, 178] = 0.0

    # Theorem 1A & 1B (Mercer PSD): r* = <z_a, z_b>/d == 1 - ||z_a - z_b||^2 / (2d)
    z_a = sys_net.m2_task(x_a)
    z_b = sys_net.m2_task(x_b)
    r_ab = spherical_reward(z_a, z_b)
    r_euclid = 1.0 - (z_a - z_b).pow(2).sum(dim=-1) / (2.0 * 256.0)
    assert float(r_ab.min()) >= -1.0 and float(r_ab.max()) <= 1.0
    assert torch.allclose(r_ab, r_euclid, atol=1e-4)

    # K_phys symmetry, identity, bounds, and anti-lying suppression
    k_ab = compute_physical_kernel_187(x_a, x_b)
    k_ba = compute_physical_kernel_187(x_b, x_a)
    k_aa = compute_physical_kernel_187(x_a, x_a)
    assert torch.allclose(k_ab, k_ba, atol=1e-6)
    assert torch.allclose(k_aa, torch.ones(B), atol=1e-6)
    assert float(k_ab.min()) > 0.0 and float(k_ab.max()) <= 1.0
    x_stand = torch.zeros(4, 187)
    x_stand[:, 0] = 0.78
    x_stand[:, 1] = 1.0
    x_stand[:, 5] = 1.0
    x_lie = x_stand.clone()
    x_lie[:, 0] = 0.25
    x_lie[:, 1:7] = torch.tensor([0.0, 0.0, -1.0, 0.0, 1.0, 0.0])  # 90 deg pitch
    x_lie[:, 113:119] = x_lie[:, 1:7]
    x_lie[:, 13:42] = 0.6
    k_lie = compute_physical_kernel_187(x_lie, x_stand)
    assert float(k_lie.max()) < 0.10, f"Expected lying K_phys < 0.10, got {k_lie}"

    # M2 MetricAlignedEncoderLoss + C^1 SobolevMetricEncoderLoss
    wp, rp = sys_net.m7_readout(z_a)
    m2_out = MetricAlignedEncoderLoss()(z_a, z_b, k_ab, wp, torch.zeros(B, 30), rp, torch.zeros(B, 4))
    assert torch.isfinite(m2_out["loss_m2_total"])
    sob_out = SobolevMetricEncoderLoss()(sys_net.m2_task, x_a, x_b, compute_sobolev=True)
    assert torch.isfinite(sob_out["loss_total"]) and torch.isfinite(sob_out["grad_cos"])

    # Action-Conditioned Hadamard Q_Psi forward, n-step TD(lambda), and survival termination -> 0.0!
    h_priv = torch.randn(B, 128)
    a_t = torch.randn(B, 29, requires_grad=True)
    dz_g = z_b - z_a
    tau = torch.zeros(B, 1)
    psi_all = sys_net.m6_succ.forward_all(z_a, h_priv, a_t, z_b, dz_g, tau)
    assert psi_all.shape == (2, B, 256)
    q_psi = sys_net.m6_succ.psi_to_q(psi_all)
    assert q_psi.shape == (2, B) and float(q_psi.min()) >= 0.0 and float(q_psi.max()) <= 1.0
    q_psi.mean().backward()
    assert a_t.grad is not None and a_t.grad.abs().sum() > 0.0

    K = 8
    z_seq = torch.randn(B, K + 1, 256)
    z_seq = torch.nn.functional.normalize(z_seq, dim=-1) * 16.0
    z_g_seq = z_seq.clone()
    dz_g_seq = torch.zeros_like(z_g_seq)
    h_next = torch.randn(B, K, 128)
    a_next = torch.randn(B, K, 29)
    surv_alive = torch.ones(B, K)
    surv_dead = torch.zeros(B, K)
    td_alive, st_alive = sys_net.m6_succ.compute_nstep_td_loss(
        sys_net.m6_succ, z_seq, h_priv, h_next, a_t.detach(), a_next, z_g_seq, dz_g_seq, tau, surv_alive, gamma=0.96
    )
    td_dead, st_dead = sys_net.m6_succ.compute_nstep_td_loss(
        sys_net.m6_succ, z_seq, h_priv, h_next, a_t.detach(), a_next, z_g_seq, dz_g_seq, tau, surv_dead, gamma=0.96
    )
    assert torch.isfinite(td_alive) and torch.isfinite(td_dead)
    # Exact survival check: surv=0 drives td_tgt_mean below 0.10 (NOT stuck at 0.50!)
    assert st_dead["plan_a/td_tgt_mean"] < 0.10, f"Survival=0 should drive Q target near 0, got {st_dead}"

    # Legacy STEVE & Turbo Strided 6-Anchor STEVE (0, 4, 8, 16, 24, 32)
    r_seq = torch.rand(2, B, H, requires_grad=True)
    v_seq = torch.rand(2, 2, B, H, requires_grad=True)
    steve_out = STEVEUnifiedActorObjective(gamma=0.98, var_eps=1e-4)(r_seq, v_seq)
    assert float(steve_out["var_reduction_ratio"]) < 1.0
    steve_out["actor_loss"].backward()
    assert r_seq.grad is not None and v_seq.grad is not None and v_seq.grad[:, :, :, 0].abs().sum() > 0.0

    anchors = (0, 4, 8, 16, 24, 32)
    r32 = torch.rand(2, B, 32, requires_grad=True)
    c32 = torch.ones(2, B, 32)
    q6 = torch.rand(2, 2, B, len(anchors), requires_grad=True)
    turbo_out = StridedSTEVETurboObjective(gamma=0.96, adaptive_var_eps=True)(r32, c32, q6, anchors=anchors)
    assert float(turbo_out["var_reduction_ratio"]) < 1.0
    assert 0.0 <= float(turbo_out["j_plan_a_mean"]) <= 1.0
    turbo_out["actor_loss"].backward()
    assert r32.grad is not None and q6.grad is not None and q6.grad[:, :, :, 0].abs().sum() > 0.0

    # 3D Muon batched-ensemble orthogonalization check
    p3d = torch.nn.Parameter(torch.randn(2, 32, 32))
    opt3d = Muon([p3d], lr=1e-3)
    p3d.pow(2).sum().backward()
    opt3d.step()
    assert torch.isfinite(p3d).all()
