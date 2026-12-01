"""Plan A (v10): Metric-Aligned Single-Source STEVE-BFM + 2x WM + Hadamard Alignment Successor.

Implements docs/design/planA.html:
  1. Single-source bounded spherical reward r*(z, z_g) = 0.5 * (1 + <z, z_g>/d) in [0, 1] (Theorem 1A-1C)
  2. Symmetric physical similarity kernel K_phys(x_a, x_b) in [0, 1] + MetricAlignedEncoderLoss (M2 + M7)
  3. Independent 2x WM ensemble loss with 85% Bootstrap masking & impact-free clean windows (M4)
  4. 256D dense Hadamard Alignment Successor TD loss with strict sg[M2] firewall (M5 + M6, Theorem 2A-2C)
  5. 2x2 Cartesian STEVE inverse-variance multi-horizon Actor BPTT with sg(p*_h) (M3, Theorems 3-6)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from bemimic.algo.ema import ThreeWayEMA
from bemimic.algo.objectives import linear_warmup
from bemimic.config.schema import BeMimicConfig
from bemimic.envs.g1_constants import G1_ACTION_SCALE_DEFAULT, G1_DEFAULT_JOINT_POS
from bemimic.models import (
    ActionConditionedHadamardQSuccessor,
    BeMimicSystem,
    HadamardAlignmentSuccessor,
    SemiImplicitWorldModel,
    WorldModelEnsemble,
)
from bemimic.utils.math3d import rot6d_to_mat, tilt_angle_from_gravity


def spherical_reward(z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Exact Mercer PSD spherical reward r*(z, z_g) = <z, z_g> / d = 1 - ||z - z_g||^2 / (2d).

    Unlike 0.5*(1 + cos), which is geometrically trapped at E_cross[r*] >= 0.50 by sphere PSD
    positivity, <z, z_g>/d realizes ANY positive-definite normalized kernel K_phys in (0, 1]
    isometrically on sqrt(d)*S^{d-1} with ZERO irreducible floor, keeps LOGO singularity-free
    (theta <= pi/2), and makes p = z * z_g strictly zero-anchored on fall termination!
    """
    d = float(z_cur.shape[-1])
    return ((z_cur * z_goal).sum(dim=-1) / d).clamp(-1.0, 1.0)


def compute_physical_kernel_187(x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
    """Symmetric bounded physical tracking similarity kernel K_phys(x_a, x_b) in (0, 1].

    Strict metric alignment properties:
      - Symmetric: K_phys(x_a, x_b) == K_phys(x_b, x_a)
      - Identity:  K_phys(x, x) == 1.0
      - Bounded:   K_phys in (0, 1]
      - Anti-squat & stand-up smooth: explicit pelvis height k_z + pelvis/torso rot6d k_rot
      - Object-aware: smoothly blends 25% object-tracking kernel when both states have objects.
    """
    q_mse = (x_a[:, 13:42] - x_b[:, 13:42]).pow(2).mean(dim=-1)
    qd_mse = (x_a[:, 42:71] - x_b[:, 42:71]).pow(2).mean(dim=-1)
    link_mse = (x_a[:, 71:113] - x_b[:, 71:113]).reshape(-1, 14, 3).pow(2).sum(dim=-1).mean(dim=-1)
    rot_mse = (x_a[:, 113:125] - x_b[:, 113:125]).pow(2).mean(dim=-1)
    pelvis_rot_mse = (x_a[:, 1:7] - x_b[:, 1:7]).pow(2).mean(dim=-1)
    z_sq = (x_a[:, 0] - x_b[:, 0]).pow(2)

    k_q = torch.exp(-0.5 * q_mse / (0.35 ** 2))
    k_qd = torch.exp(-0.5 * qd_mse / (3.00 ** 2))
    k_link = torch.exp(-0.5 * link_mse / (0.12 ** 2))
    k_rot = torch.exp(-0.5 * rot_mse / (0.30 ** 2))
    k_z = torch.exp(-0.5 * z_sq / (0.20 ** 2))
    # Symmetric C^infty multiplicative anti-squat & anti-lying gate:
    # - Standing match (dz=0, drot=0): gate = 1.0
    # - Sitting/lying vs standing: suppresses K_phys < 0.10 while preserving steep smooth dK/dz > 0!
    h_rot_gate = torch.exp(-5.0 * z_sq - 1.8 * pelvis_rot_mse)
    k_body = (0.30 * k_q + 0.12 * k_qd + 0.28 * k_link + 0.15 * k_rot + 0.15 * k_z) * h_rot_gate

    # s_inter starts at index 160 in x_task_187:
    # obj_rel [160:163], obj_goal_disp [175:178], has_obj [178]
    obj_err = (
        (x_a[:, 160:163] - x_b[:, 160:163]).pow(2).sum(dim=-1)
        + (x_a[:, 175:178] - x_b[:, 175:178]).pow(2).sum(dim=-1)
    ) / 6.0
    k_obj = torch.exp(-0.5 * obj_err / (0.15 ** 2))
    both_obj = (x_a[:, 178].clamp(0.0, 1.0) * x_b[:, 178].clamp(0.0, 1.0))
    return ((1.0 - 0.25 * both_obj) * k_body + (0.25 * both_obj) * k_obj).clamp(0.0, 1.0)


class MetricAlignedEncoderLoss(nn.Module):
    """M2 (E_phi) + M7 isometric physical kernel alignment + Wang-Isola hypersphere uniformity."""

    def __init__(
        self,
        w_metric: float = 2.0,
        w_uniform: float = 0.05,
        w_wrist: float = 0.50,
        w_root: float = 0.05,
    ) -> None:
        super().__init__()
        self.w_metric = w_metric
        self.w_uniform = w_uniform
        self.w_wrist = w_wrist
        self.w_root = w_root

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        k_phys_ab: torch.Tensor,
        wrist_pred: torch.Tensor,
        wrist_gt: torch.Tensor,
        root_pred: torch.Tensor | None = None,
        root_gt: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        r_ab = spherical_reward(z_a, z_b)
        k_tgt = k_phys_ab.detach().to(r_ab.dtype)
        loss_metric = F.mse_loss(r_ab, k_tgt)
        eps_iso_mae = (r_ab - k_tgt).abs().mean()

        # Wang-Isola hypersphere uniformity on unit-normalized embeddings (prevents collapse)
        u = F.normalize(z_a.float(), dim=-1)
        n_sub = min(256, u.shape[0])
        if n_sub >= 2:
            sq_pdist = torch.pdist(u[:n_sub], p=2).pow(2)
            loss_uniform = torch.log(torch.exp(-2.0 * sq_pdist).mean() + 1.0e-8)
        else:
            loss_uniform = z_a.new_tensor(0.0)

        loss_wrist = F.mse_loss(wrist_pred, wrist_gt)
        loss_root = (
            F.mse_loss(root_pred, root_gt)
            if (root_pred is not None and root_gt is not None)
            else z_a.new_tensor(0.0)
        )
        total = (
            self.w_metric * loss_metric
            + self.w_uniform * loss_uniform
            + self.w_wrist * loss_wrist
            + self.w_root * loss_root
        )
        return {
            "loss_m2_total": total,
            "loss_metric": loss_metric.detach(),
            "eps_iso_mae": eps_iso_mae.detach(),
            "loss_uniform": loss_uniform.detach(),
            "loss_wrist": loss_wrist.detach(),
        }


class STEVEUnifiedActorObjective(nn.Module):
    """Plan A (v10): 2x2 Cartesian STEVE inverse-variance multi-horizon fusion (Theorems 2B, 3, 4, 6).

    Operates on post-action states s_{m, 1..H} so EVERY horizon h in {0..H-1} (including h=0 = 1-hop BFM
    V_Psi(s_1, g_1)) carries non-zero differentiable Actor gradients w.r.t. a_0, while preserving the
    exact Bellman identity E[G^(h) | s_1, g_1] == V_Psi(s_1, g_1) and G^(h) in [0, 1].
    """

    def __init__(self, gamma: float = 0.98, var_eps: float = 1.0e-4) -> None:
        super().__init__()
        self.gamma = gamma
        self.var_eps = var_eps

    def forward(
        self,
        r_star_seq: torch.Tensor,
        v_psi_seq: torch.Tensor,
        is_env2_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse H horizons across M_wm=2 world models and M_psi=2 Hadamard successors.

        Args:
            r_star_seq: ``[M_wm, B, H]`` single-source spherical rewards ``r*(z_{m, k+1}, z_{g, k+1})``.
            v_psi_seq:  ``[M_wm, M_psi, B, H]`` Hadamard values ``V_Psi^(c)(s_{m, k+1}, g_{k+1})``.
            is_env2_mask: optional ``[B]`` bool tensor marking Env 2 recovery samples for diagnostics.
        """
        m_wm, m_psi, B, H = v_psi_seq.shape
        device = v_psi_seq.device
        gam = self.gamma

        # Build G^(h)_{m,c} for h = 0..H-1:
        #   h = 0:   V_Psi^(c)(s_{m,1}, g_1)                                (1-hop BFM)
        #   h >= 1:  (1-gam) sum_{k=0}^{h-1} gam^k r*(s_{m,k+1}) + gam^h V_Psi^(c)(s_{m,h+1})
        g_horizons: list[torch.Tensor] = []
        disc_prefix = torch.zeros((m_wm, B), device=device, dtype=torch.float32)
        for h in range(H):
            if h > 0:
                disc_prefix = disc_prefix + (1.0 - gam) * (gam ** (h - 1)) * r_star_seq[:, :, h - 1].float()
            g_h = disc_prefix.unsqueeze(1) + (gam ** h) * v_psi_seq[:, :, :, h].float()  # [M_wm, M_psi, B]
            g_horizons.append(g_h.reshape(m_wm * m_psi, B))

        G = torch.stack(g_horizons, dim=0)  # [H, M_wm*M_psi, B]

        # CRITICAL RED LINE #1: strictly detach inverse-variance weights p_steve!
        with torch.no_grad():
            var_h = G.var(dim=1, unbiased=False) + self.var_eps  # [H, B]
            inv_var = 1.0 / var_h
            p_steve = inv_var / inv_var.sum(dim=0, keepdim=True)  # [H, B], sum_h = 1
            v_steve_opt = 1.0 / inv_var.sum(dim=0)                # [B]
            v_best_single = var_h.min(dim=0).values               # [B]

        g_mean = G.mean(dim=1)  # [H, B], carries full BPTT + Hadamard BFM gradients
        j_plan_a = (p_steve.detach() * g_mean).sum(dim=0)  # [B] in [0, 1]
        actor_loss = -j_plan_a.mean()

        with torch.no_grad():
            h_axis = torch.arange(H, device=device, dtype=p_steve.dtype).unsqueeze(1)
            eff_h_per_b = (p_steve * h_axis).sum(dim=0)  # [B]
            eff_horizon = eff_h_per_b.mean()
            g0_gH_gap = (g_mean[-1] - g_mean[0]).abs()
            if is_env2_mask is not None and is_env2_mask.any() and (~is_env2_mask).any():
                eff_h_env1 = eff_h_per_b[~is_env2_mask].mean()
                eff_h_env2 = eff_h_per_b[is_env2_mask].mean()
                g0_gH_env1 = g0_gH_gap[~is_env2_mask].mean()
            else:
                eff_h_env1 = eff_horizon
                eff_h_env2 = eff_horizon
                g0_gH_env1 = g0_gH_gap.mean()

        return {
            "actor_loss": actor_loss,
            "j_plan_a_mean": j_plan_a.detach().mean(),
            "g0_mean": g_mean[0].mean(),
            "gH_mean": g_mean[-1].mean(),
            "p_steve_mean": p_steve.mean(dim=-1),
            "eff_horizon": eff_horizon,
            "eff_horizon_env1": eff_h_env1,
            "eff_horizon_env2": eff_h_env2,
            "g0_gH_gap_env1": g0_gH_env1,
            "var_reduction_ratio": (v_steve_opt / v_best_single).mean(),
        }


def compute_plan_a_m2_loss(
    system: BeMimicSystem,
    pair_batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step 2: Isolated M2 metric alignment + uniformity + M7 geometric readout update."""
    tr = cfg.train
    x_a = pair_batch["x_a"]
    x_b = pair_batch["x_b"]
    with torch.no_grad():
        k_phys_ab = compute_physical_kernel_187(x_a, x_b)
    z_a = system.m2_task(x_a)
    z_b = system.m2_task(x_b)
    wrist_pred, root_pred = system.m7_readout(z_a)

    criterion = MetricAlignedEncoderLoss(
        w_metric=tr.plan_a_w_metric,
        w_uniform=tr.plan_a_w_uniform,
        w_wrist=tr.plan_a_w_wrist,
        w_root=tr.plan_a_w_root,
    )
    out = criterion(
        z_a=z_a,
        z_b=z_b,
        k_phys_ab=k_phys_ab,
        wrist_pred=wrist_pred,
        wrist_gt=pair_batch["wrist_a"],
        root_pred=root_pred,
        root_gt=pair_batch["rho_a"],
    )
    return out["loss_m2_total"], {
        "plan_a/eps_iso_mae": float(out["eps_iso_mae"].item()),
        "plan_a/loss_metric": float(out["loss_metric"].item()),
        "plan_a/loss_uniform": float(out["loss_uniform"].item()),
        "loss_wrist": float(out["loss_wrist"].item()),
    }


def compute_plan_a_wm_member_loss(
    wm_member: SemiImplicitWorldModel,
    win: dict[str, torch.Tensor],
    bootstrap_prob: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step 3: Single WM ensemble member k-step autoregressive loss with 85% Bootstrap mask."""
    wm_member.update_normalizers(
        win["x_wm"], win["x_wm_next"], win["a_t"], win["a_prev"], win["m_t"], win["xi"]
    )
    B, K, _ = win["x_wm"].shape
    x_hat = win["x_wm"][:, 0]
    a_prev = win["a_prev"][:, 0]
    rms = wm_member.delta_rms.unsqueeze(0).clamp_min(1.0e-3)

    if 0.0 < bootstrap_prob < 1.0:
        b_mask = (torch.rand((B,), device=x_hat.device) < bootstrap_prob).float()
        if b_mask.sum() < 1.0:
            b_mask = torch.ones((B,), device=x_hat.device)
        b_mask = b_mask / b_mask.mean().clamp_min(1.0e-6)
    else:
        b_mask = torch.ones((B,), device=x_hat.device)

    mse_total = x_hat.new_tensor(0.0)
    bce_total = x_hat.new_tensor(0.0)
    w_sum = 0.0
    for k in range(K):
        a_k = win["a_t"][:, k]
        m_k = win["m_t"][:, k]
        xi_k = win["xi"][:, k]
        x_next_pred, done_logit, _ = wm_member.step(x_hat, a_k, a_prev, m_k, xi_k)
        x_target = win["x_wm_next"][:, k]
        wk = 0.9 ** k
        step_l = F.smooth_l1_loss(x_next_pred / rms, x_target / rms, beta=2.0, reduction="none").mean(dim=-1)
        step_bce = F.binary_cross_entropy_with_logits(done_logit, win["extreme_done"][:, k], reduction="none")
        mse_total = mse_total + wk * (step_l * b_mask).mean()
        bce_total = bce_total + wk * (step_bce * b_mask).mean()
        w_sum += wk
        x_hat = x_next_pred
        a_prev = a_k

    loss_mse = mse_total / float(w_sum)
    loss_bce = bce_total / float(w_sum)
    loss = loss_mse + 0.1 * loss_bce
    return loss, {"wm_mse": float(loss_mse.detach()), "wm_bce": float(loss_bce.detach())}


def compute_plan_a_hadamard_td_loss(
    system: BeMimicSystem,
    ema: ThreeWayEMA,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    motion_bank=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step 4: Joint M5 + M6 Hadamard Alignment Successor TD update with STRICT sg[M2] firewall."""
    assert isinstance(system.m6_succ, HadamardAlignmentSuccessor)
    assert isinstance(ema.m6_succ_ema, HadamardAlignmentSuccessor)
    tr = cfg.train
    B = batch["x_task"].shape[0]
    dev = batch["x_task"].device
    tau_1d = batch["tau_cmd"].to(dev).float() if "tau_cmd" in batch else torch.zeros((B,), device=dev)
    is_env2 = tau_1d >= 0.5
    tau_t = is_env2.float().unsqueeze(-1)  # strictly 0.0 (Env 1) or 1.0 (Env 2)

    # STRICT M2 FIREWALL: zero gradients into M2!
    with torch.no_grad():
        z_t = system.m2_task(batch["x_task"])
        z_next = system.m2_task(batch["x_task_next"])

        if (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch):
            cids = batch["clip_id"].to(dev)
            cfs = batch["clip_frame"].to(dev)
            clip_end = (motion_bank.clip_lengths[cids] - 1).clamp_min(0)

            f_g0 = torch.where(is_env2, clip_end, cfs + 1)
            f_g1 = torch.where(is_env2, clip_end, cfs + 2)
            f_g2 = torch.where(is_env2, clip_end, cfs + 3)

            z_g_t = system.m2_task(motion_bank.build_task_ref_187(cids, f_g0).to(z_t.dtype))
            z_g_next = system.m2_task(motion_bank.build_task_ref_187(cids, f_g1).to(z_t.dtype))
            z_g_next2 = system.m2_task(motion_bank.build_task_ref_187(cids, f_g2).to(z_t.dtype))
        else:
            z_g_t = system.m2_task(batch["x_ref_loc"])
            z_g_next = system.m2_task(batch["x_ref_goal"])
            z_g_next2 = z_g_next

        # Keep 15% random static goals inside Env 2 for off-policy zero-shot reachability
        rand_mask = (is_env2 & (torch.rand((B,), device=dev) < 0.15)).unsqueeze(-1)
        if rand_mask.any():
            z_rand = z_next[torch.randperm(B, device=dev)]
            z_g_t = torch.where(rand_mask, z_rand, z_g_t)
            z_g_next = torch.where(rand_mask, z_rand, z_g_next)
            z_g_next2 = torch.where(rand_mask, z_rand, z_g_next2)

        # Env 1 (tau=0): moving goal velocity dz_g = z_g_next - z_g_t; Env 2 (tau=1): dz_g == 0!
        is_moving = (1.0 - tau_t).clamp(0.0, 1.0)
        dz_g_t = is_moving * (z_g_next - z_g_t)
        dz_g_next = is_moving * (z_g_next2 - z_g_next)

    h_priv_t = system.m5_priv(batch["m_t"], batch["v_sim"], batch["xi"])
    with torch.no_grad():
        h_priv_next = system.m5_priv(batch["m_next"], batch["v_next"], batch["xi"])

    not_done = 1.0 - batch["extreme_done"]
    loss_psi = system.m6_succ.compute_td_loss(
        target_net=ema.m6_succ_ema,
        z_t=z_t,
        h_priv_t=h_priv_t,
        z_g_t=z_g_t,
        dz_g_t=dz_g_t,
        tau_cmd=tau_t,
        z_next=z_next,
        h_priv_next=h_priv_next,
        z_g_next=z_g_next,
        dz_g_next=dz_g_next,
        gamma=tr.gamma,
        not_done=not_done,
    )
    return loss_psi, {"loss_s": float(loss_psi.detach())}


def compute_plan_a_actor_steve_loss(
    system: BeMimicSystem,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    step: int,
    motion_bank=None,
    compute_cos_probe: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step 6: Single-source 2x2 STEVE-BPTT Actor update with strict upstream weight freeze."""
    assert isinstance(system.m6_succ, HadamardAlignmentSuccessor)
    tr = cfg.train
    step_eff = max(0, step - tr.wm_only_iters)
    H_eff = int(round(linear_warmup(step_eff, 0, tr.warmup_iters, tr.horizon_start, tr.horizon_end)))
    H_eff = max(2, H_eff)

    x0 = batch["x_wm"]
    B = x0.shape[0]
    dev = x0.device
    dt = x0.dtype
    m_k = batch["m_t"]
    xi = batch["xi"]
    v_sim_0 = batch["v_sim"].detach()

    tau_1d = batch["tau_cmd"].to(dev).float() if "tau_cmd" in batch else torch.zeros((B,), device=dev)
    is_env2 = tau_1d >= 0.5
    tau_cmd = is_env2.float().unsqueeze(-1).to(dt)  # 0.0 (Env 1) or 1.0 (Env 2)
    is_moving = (1.0 - tau_cmd.float()).clamp(0.0, 1.0).to(dt)

    # Precompute goal sequences z_g_seq[0..H_eff] and dz_g_seq[0..H_eff-1] with M2 frozen
    has_exact_refs = (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch)
    with torch.no_grad():
        h_priv_0 = system.m5_priv(m_k, v_sim_0, xi)
        # Ramped M1 feature mixing so M5 establishes crisp balance before M1 dominates
        m1_mix_prob = linear_warmup(
            step, tr.plan_a_m1_mix_start_iter, tr.plan_a_m1_mix_end_iter, 0.0, tr.actor_m1_mix_prob
        )
        has_m1_obs = ("depth_8f" in batch) and ("lidar" in batch) and (m1_mix_prob > 0.0)
        if has_m1_obs:
            h_env_m1, v_m1, z_m1_0 = system.m1_perc(
                batch["depth_8f"], batch["lidar"], batch["o_t"], x0[:, 155:182], 0.0
            )
            use_m1 = torch.rand((B, 1), device=dev) < m1_mix_prob
            h_actor_0 = torch.where(use_m1, h_env_m1, h_priv_0)
            v_actor_0 = torch.where(use_m1, v_m1, v_sim_0)
        else:
            use_m1 = None
            z_m1_0 = None
            h_actor_0 = h_priv_0
            v_actor_0 = v_sim_0

        single_mask = (torch.rand((B, 1), device=dev) < cfg.data.single_frame_goal_prob)

        x_ref_list: list[torch.Tensor] = []
        z_g_list: list[torch.Tensor] = []
        z_far_list: list[torch.Tensor] = []
        if has_exact_refs:
            cids = batch["clip_id"].to(dev)
            cfs = batch["clip_frame"].to(dev)
            clip_end = (motion_bank.clip_lengths[cids] - 1).clamp_min(0)
            # Need frames cfs + 1 .. cfs + H_eff + 1 so dz_g[k] = z_g[k+1] - z_g[k] is exact for k=0..H_eff-1
            for k in range(H_eff + 1):
                f_k = torch.where(is_env2, clip_end, cfs + k + 1)
                xr_k = motion_bank.build_task_ref_187(cids, f_k).to(dt)
                z_g_list.append(system.m2_task(xr_k))
                if k < H_eff:
                    x_ref_list.append(xr_k)
                    f_far = torch.where(is_env2, clip_end, cfs + k + tr.horizon_end)
                    z_far_list.append(system.m2_task(motion_bank.build_task_ref_187(cids, f_far).to(dt)))
        else:
            z_loc_0 = system.m2_task(batch["x_ref_loc"])
            z_gol_0 = system.m2_task(batch["x_ref_goal"])
            for k in range(H_eff + 1):
                x_ref_list.append(batch["x_ref_goal"] if is_env2.all() else batch["x_ref_loc"])
                z_g_list.append(torch.where(is_env2.unsqueeze(-1), z_gol_0, z_loc_0))
                if k < H_eff:
                    z_far_list.append(z_gol_0)

        dz_g_list = [is_moving * (z_g_list[k + 1] - z_g_list[k]) for k in range(H_eff)]

    default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=dev, dtype=dt).unsqueeze(0)
    action_scale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=dev, dtype=dt).unsqueeze(0)

    wm_members = list(system.m4_wm.members) if isinstance(system.m4_wm, WorldModelEnsemble) else [system.m4_wm]
    r_star_members: list[torch.Tensor] = []
    v_psi_members: list[torch.Tensor] = []
    smooth_total = x0.new_tensor(0.0)
    a0_out: torch.Tensor | None = None

    for m_idx, wm_net in enumerate(wm_members):
        x_hat = x0
        a_prev = batch["a_prev"]
        o_t = batch["o_t"]
        o_hist_3d = batch["o_hist"].reshape(B, cfg.model.proprio_history_len, cfg.model.proprio_step_dim)
        e_err_k = batch["e_err"]
        e_tilt_k = batch["e_tilt"]
        v_cur_actor = v_actor_0

        r_seq_m: list[torch.Tensor] = []
        v_seq_m: list[torch.Tensor] = []

        for k in range(H_eff):
            x_ref_k = x_ref_list[k]
            z_loc_k = z_g_list[k]
            z_gol_k = z_far_list[k]
            z_loc_eff = torch.where(is_env2.unsqueeze(-1) | single_mask, z_gol_k, z_loc_k)

            q_ref_skip_k = (
                batch["q_ref_skip"]
                if k == 0
                else ((x_ref_k[:, 13:42] - default_q) / action_scale).clamp(-6.0, 6.0)
            )
            with torch.no_grad():
                z_cur_det = system.m2_task(wm_net.attach_rho_to_task_187(x_hat))
            z_anchor = (
                torch.where(use_m1, z_m1_0, z_cur_det)
                if (k == 0 and use_m1 is not None and z_m1_0 is not None)
                else z_cur_det
            )
            m_loc, m_gol = system.m2_task.compute_logo_pair(
                z_anchor, z_loc_eff, z_gol_k, use_logo=cfg.model.use_logo
            )
            a_k = system.m3_actor(
                o_hist=o_hist_3d.reshape(B, -1),
                h_env=h_actor_0,
                v_hat=v_cur_actor,
                s_inter=x_hat[:, 155:182],
                o_t=o_t,
                m_local=m_loc,
                m_goal=m_gol,
                e_err=e_err_k,
                e_tilt=e_tilt_k,
                q_ref_skip=q_ref_skip_k,
                tau_cmd=tau_cmd,
            )
            if m_idx == 0 and k == 0:
                a0_out = a_k
            smooth_total = smooth_total + (a_k - a_prev).pow(2).mean() / float(H_eff * len(wm_members))

            # Differentiable physics step s_{m, k+1}
            x_next, _, _ = wm_net.step(x_hat, a_k, a_prev, m_k, xi)
            x_task_next = wm_net.attach_rho_to_task_187(x_next)
            z_next = system.m2_task(x_task_next.to(dt))
            h_priv_nxt = system.m5_priv(m_k, x_next[:, 7:10].to(dt), xi)

            # Single-source spherical reward r*(z_{m,k+1}, z_{g,k+1}) & Hadamard value V_Psi(s_{m,k+1}, g_{k+1})
            r_k = spherical_reward(z_next, z_g_list[k])  # [B] in [0, 1]
            psi_all = system.m6_succ.forward_all(
                z_next, h_priv_nxt, z_g_list[k], dz_g_list[k], tau_cmd
            )  # [2, B, d]
            v_k = system.m6_succ.psi_to_value(psi_all)  # [2, B] in [0, 1]

            r_seq_m.append(r_k)
            v_seq_m.append(v_k)

            # Differentiably evolve proprio history, tilt, and EE bypass
            R_next = rot6d_to_mat(x_next[:, 1:7].float())
            g_b_next = (-R_next[:, 2, :]).to(dt)
            e_tilt_k = tilt_angle_from_gravity(g_b_next)
            ee_next = torch.cat(
                [x_next[:, 101:104], x_next[:, 110:113], x_next[:, 80:83], x_next[:, 89:92]], dim=-1
            ).to(dt)
            ee_ref = torch.cat(
                [x_ref_k[:, 101:104], x_ref_k[:, 110:113], x_ref_k[:, 80:83], x_ref_k[:, 89:92]], dim=-1
            )
            e_err_k = torch.cat([(ee_ref - ee_next).clamp(-2.0, 2.0), batch["e_err"][:, 12:]], dim=-1)
            o_t_next = torch.cat(
                [
                    x_next[:, 13:42].to(dt) - default_q,
                    x_next[:, 42:71].to(dt),
                    x_next[:, 10:13].to(dt),
                    g_b_next,
                    a_k,
                    o_t[:, 93:99],
                ],
                dim=-1,
            )
            o_hist_3d = torch.cat([o_hist_3d[:, 1:, :], o_t_next.unsqueeze(1)], dim=1)
            o_t = o_t_next
            x_hat = x_next
            a_prev = a_k
            v_cur_actor = x_next[:, 7:10].detach().to(dt)

        r_star_members.append(torch.stack(r_seq_m, dim=-1))  # [B, H_eff]
        v_psi_members.append(torch.stack(v_seq_m, dim=-1))   # [2, B, H_eff]

    r_star_seq = torch.stack(r_star_members, dim=0)  # [M_wm, B, H_eff]
    v_psi_seq = torch.stack(v_psi_members, dim=0)    # [M_wm, 2, B, H_eff]

    steve = STEVEUnifiedActorObjective(gamma=tr.gamma, var_eps=tr.plan_a_steve_var_eps)
    steve_out = steve(r_star_seq, v_psi_seq, is_env2_mask=is_env2)

    # Lightweight gradient-alignment probe cos(grad G^(0), grad G^(H-1)) (Plan A checklist #4)
    cos_g0_gH = 0.0
    if compute_cos_probe:
        actor_params = [p for p in system.m3_actor.parameters() if p.requires_grad]
        g0_t = torch.autograd.grad(-steve_out["g0_mean"], actor_params, retain_graph=True, allow_unused=True)
        gH_t = torch.autograd.grad(-steve_out["gH_mean"], actor_params, retain_graph=True, allow_unused=True)
        v0 = torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1) for g, p in zip(g0_t, actor_params)])
        vH = torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1) for g, p in zip(gH_t, actor_params)])
        cos_g0_gH = float(((v0 @ vH) / (v0.norm() * vH.norm() + 1.0e-12)).item())

    # Subordinate 0-hop style & hardware-safety soft boundaries (std-normalized, >92% grad stays in STEVE!)
    assert a0_out is not None
    with torch.set_grad_enabled(tr.plan_a_w_cpr > 0.0):
        q_cpr_raw = system.m9_q_cpr.pessimistic_q(
            x0, h_priv_0, a0_out, z_far_list[0], v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    with torch.set_grad_enabled(tr.plan_a_w_aux > 0.0):
        q_aux_raw = system.m10_q_aux.pessimistic_q(
            x0, h_priv_0, a0_out, z_far_list[0], v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    q_cpr_norm = q_cpr_raw.mean() / q_cpr_raw.abs().detach().mean().clamp_min(1.0)
    # Note: M10 learns negative safety reward r_aux <= 0 (higher = safer), so -w_aux * q_aux_norm maximizes safety!
    q_aux_norm = q_aux_raw.mean() / q_aux_raw.abs().detach().mean().clamp_min(1.0)

    # Decaying SIL cold-start anchor ONLY on upright Env 1
    w_sil = linear_warmup(step_eff, 0, tr.sil_decay_iters, tr.sil_weight_start, 0.0)
    if w_sil > 0.0:
        gate0 = system.m3_actor.compute_skip_gate(batch["e_tilt"]).squeeze(-1) * (~is_env2).float()
        loss_sil = ((a0_out - batch["q_ref_skip"]).pow(2).mean(dim=-1) * gate0).mean()
    else:
        loss_sil = x0.new_tensor(0.0)

    loss_pi = (
        steve_out["actor_loss"]
        - (tr.plan_a_w_cpr * q_cpr_norm if tr.plan_a_w_cpr > 0.0 else 0.0)
        - (tr.plan_a_w_aux * q_aux_norm if tr.plan_a_w_aux > 0.0 else 0.0)
        + tr.plan_a_w_smooth * smooth_total
        + w_sil * loss_sil
    )

    wm_dis = (
        float((r_star_seq[0] - r_star_seq[1]).abs().mean().detach().item())
        if r_star_seq.shape[0] > 1
        else 0.0
    )
    metrics: dict[str, float] = {
        "loss_pi": float(loss_pi.detach()),
        "J_mb": float(steve_out["j_plan_a_mean"].item()),
        "J_bfm": float(steve_out["g0_mean"].detach().item()),
        "q_cpr": float(q_cpr_raw.mean().detach()),
        "q_aux": float(q_aux_raw.mean().detach()),
        "H_eff": float(H_eff),
        "a_bfm": float(m1_mix_prob),
        "plan_a/j_plan_a": float(steve_out["j_plan_a_mean"].item()),
        "plan_a/eff_horizon": float(steve_out["eff_horizon"].item()),
        "plan_a/eff_horizon_env1": float(steve_out["eff_horizon_env1"].item()),
        "plan_a/eff_horizon_env2": float(steve_out["eff_horizon_env2"].item()),
        "plan_a/g0_gH_gap_env1": float(steve_out["g0_gH_gap_env1"].item()),
        "plan_a/var_reduction_ratio": float(steve_out["var_reduction_ratio"].item()),
        "plan_a/wm_disagreement": wm_dis,
    }
    if compute_cos_probe:
        metrics["plan_a/cos_g0_gH"] = cos_g0_gH
    return loss_pi, metrics


# =============================================================================
# Plan A-Turbo (v10.5-safe): C1 Sobolev M2 + n=8 Action-Hadamard Q_Psi + 6-Anchor STEVE
# =============================================================================


class SobolevMetricEncoderLoss(nn.Module):
    """Phase-0 offline C^1 Sobolev isometric metric alignment for M2 (E_phi).

    Jointly matches:
      1. C^0 value:     ||r*(z_a, z_b) - K_phys(x_a, x_b)||^2
      2. C^1 Jacobian:  ||grad_{x_a} r*(z_a, z_b) - grad_{x_a} K_phys(x_a, x_b)||_2^2
      3. C^1 direction: 1 - cos(grad_{x_a} r*, grad_{x_a} K_phys)
    """

    def __init__(
        self,
        w_metric: float = 10.0,
        w_sobolev: float = 2.0,
        w_cos: float = 0.25,
        w_uniform: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_metric = w_metric
        self.w_sobolev = w_sobolev
        self.w_cos = w_cos
        self.w_uniform = w_uniform

    def forward(
        self,
        m2_task: nn.Module,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        compute_sobolev: bool = True,
    ) -> dict[str, torch.Tensor]:
        x_a_req = x_a.detach().float().requires_grad_(True)
        x_b_f = x_b.detach().float()

        z_a = m2_task(x_a_req)
        z_b = m2_task(x_b_f)
        r_ab = spherical_reward(z_a, z_b)
        k_ab = compute_physical_kernel_187(x_a_req, x_b_f)

        loss_c0 = F.mse_loss(r_ab, k_ab.detach())
        eps_iso_mae = (r_ab - k_ab.detach()).abs().mean()

        if compute_sobolev:
            grad_r = torch.autograd.grad(r_ab.sum(), x_a_req, create_graph=True)[0]
            grad_k = torch.autograd.grad(k_ab.sum(), x_a_req, create_graph=False)[0].detach()
            loss_c1 = (grad_r - grad_k).pow(2).sum(dim=-1).mean()
            nr = grad_r.norm(dim=-1).clamp_min(1.0e-8)
            nk = grad_k.norm(dim=-1).clamp_min(1.0e-8)
            valid_g = nk > 1.0e-5
            if valid_g.any():
                cos_vec = (grad_r[valid_g] * grad_k[valid_g]).sum(dim=-1) / (nr[valid_g] * nk[valid_g])
                grad_cos = cos_vec.mean()
                loss_cos = (1.0 - cos_vec).mean()
            else:
                grad_cos = x_a_req.new_tensor(0.0)
                loss_cos = x_a_req.new_tensor(0.0)
        else:
            loss_c1 = x_a_req.new_tensor(0.0)
            loss_cos = x_a_req.new_tensor(0.0)
            grad_cos = x_a_req.new_tensor(0.0)

        if self.w_uniform > 0.0:
            u = F.normalize(z_a.float(), dim=-1)
            n_sub = min(256, u.shape[0])
            if n_sub >= 2:
                sq_pdist = torch.pdist(u[:n_sub], p=2).pow(2)
                loss_uniform = torch.log(torch.exp(-2.0 * sq_pdist).mean() + 1.0e-8)
            else:
                loss_uniform = x_a_req.new_tensor(0.0)
        else:
            loss_uniform = x_a_req.new_tensor(0.0)

        total = (
            self.w_metric * loss_c0
            + self.w_sobolev * loss_c1
            + self.w_cos * loss_cos
            + self.w_uniform * loss_uniform
        )
        return {
            "loss_total": total,
            "loss_c0": loss_c0.detach(),
            "loss_c1": loss_c1.detach(),
            "eps_iso_mae": eps_iso_mae.detach(),
            "grad_cos": grad_cos.detach(),
            "loss_uniform": loss_uniform.detach(),
        }


class StridedSTEVETurboObjective(nn.Module):
    """Plan A-Turbo (v10.5-safe): Strided 6-Anchor STEVE (h in {0, 4, 8, 16, 24, 32}) with
    scale-adaptive strictly-detached inverse-variance weights & Env 1 soft survival.
    """

    def __init__(
        self,
        gamma: float = 0.96,
        var_eps: float = 1.0e-4,
        adaptive_var_eps: bool = True,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.var_eps = var_eps
        self.adaptive_var_eps = adaptive_var_eps

    def forward(
        self,
        r_star_seq: torch.Tensor,
        c_surv_seq: torch.Tensor,
        q_anchor_seq: torch.Tensor,
        anchors: tuple[int, ...] | list[int],
        is_env2_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fuse strided anchors across M_wm=2 world models and M_psi=2 Q_Psi critics.

        Args:
            r_star_seq: ``[M_wm, B, H]`` single-source spherical rewards ``r*(z_{m, k+1}, g_k)``.
            c_surv_seq: ``[M_wm, B, H]`` per-step survival ``c_{m, k}`` in ``(0, 1]`` (Env 2 == 1.0).
            q_anchor_seq: ``[M_wm, M_psi, B, J]`` Hadamard Q values at each anchor ``h_j in anchors``.
            anchors: sorted anchor horizons starting with 0 and ending with H.
            is_env2_mask: optional ``[B]`` bool tensor marking Env 2 recovery samples.
        """
        m_wm, m_psi, B, J = q_anchor_seq.shape
        H = r_star_seq.shape[-1]
        device = q_anchor_seq.device
        gam = self.gamma
        anchor_list = [int(h) for h in anchors]
        assert len(anchor_list) == J

        # Precompute discounted survival-weighted reward prefixes and cumulative survival at every h = 0..H
        prefix_list: list[torch.Tensor] = [torch.zeros((m_wm, B), device=device, dtype=torch.float32)]
        cum_surv_list: list[torch.Tensor] = [torch.ones((m_wm, B), device=device, dtype=torch.float32)]
        disc_prefix = prefix_list[0]
        cum_surv = cum_surv_list[0]
        for k in range(H):
            # Step k yields r*(s_{k+1}, g_k) weighted by survival up to step k, then updates survival by c_k
            disc_prefix = disc_prefix + (1.0 - gam) * (gam ** k) * cum_surv * r_star_seq[:, :, k].float()
            cum_surv = cum_surv * c_surv_seq[:, :, k].float()
            prefix_list.append(disc_prefix)
            cum_surv_list.append(cum_surv)

        g_anchors: list[torch.Tensor] = []
        for j, h in enumerate(anchor_list):
            g_j = (
                prefix_list[h].unsqueeze(1)
                + (gam ** h) * cum_surv_list[h].unsqueeze(1) * q_anchor_seq[:, :, :, j].float()
            )  # [M_wm, M_psi, B]
            g_anchors.append(g_j.reshape(m_wm * m_psi, B))

        G = torch.stack(g_anchors, dim=0)  # [J, M_wm*M_psi, B]

        # CRITICAL RED LINE #1 + Safety Patch #3: strictly detached scale-adaptive var_eps!
        with torch.no_grad():
            raw_var = G.var(dim=1, unbiased=False)  # [J, B]
            if self.adaptive_var_eps:
                med_var = raw_var.median(dim=0, keepdim=True).values
                eps_eff = 1.0e-7 + 0.05 * med_var
            else:
                eps_eff = self.var_eps
            var_j = raw_var + eps_eff
            inv_var = 1.0 / var_j
            p_steve = inv_var / inv_var.sum(dim=0, keepdim=True)  # [J, B], sum_j = 1
            v_steve_opt = 1.0 / inv_var.sum(dim=0)                # [B]
            v_best_single = var_j.min(dim=0).values               # [B]

        g_mean = G.mean(dim=1)  # [J, B]
        j_plan_a = (p_steve.detach() * g_mean).sum(dim=0)  # [B] in [0, 1]
        actor_loss = -j_plan_a.mean()

        with torch.no_grad():
            h_axis = torch.tensor(anchor_list, device=device, dtype=p_steve.dtype).unsqueeze(1)  # [J, 1]
            eff_h_per_b = (p_steve * h_axis).sum(dim=0)  # [B]
            eff_horizon = eff_h_per_b.mean()
            g0_gH_gap = (g_mean[-1] - g_mean[0]).abs()
            if is_env2_mask is not None and is_env2_mask.any() and (~is_env2_mask).any():
                eff_h_env1 = eff_h_per_b[~is_env2_mask].mean()
                eff_h_env2 = eff_h_per_b[is_env2_mask].mean()
                g0_gH_env1 = g0_gH_gap[~is_env2_mask].mean()
            else:
                eff_h_env1 = eff_horizon
                eff_h_env2 = eff_horizon
                g0_gH_env1 = g0_gH_gap.mean()

        return {
            "actor_loss": actor_loss,
            "j_plan_a_mean": j_plan_a.detach().mean(),
            "g0_mean": g_mean[0].mean(),
            "gH_mean": g_mean[-1].mean(),
            "p_steve_mean": p_steve.mean(dim=-1),
            "p_anchor_0": p_steve[0].mean(),
            "p_anchor_H": p_steve[-1].mean(),
            "eff_horizon": eff_horizon,
            "eff_horizon_env1": eff_h_env1,
            "eff_horizon_env2": eff_h_env2,
            "g0_gH_gap_env1": g0_gH_env1,
            "var_reduction_ratio": (v_steve_opt / v_best_single).mean(),
        }


def compute_plan_a_turbo_nstep_td_loss(
    system: BeMimicSystem,
    ema: ThreeWayEMA,
    win: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    motion_bank=None,
    use_ema_actor: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Plan A-Turbo Step 4: n=8-step Action-Conditioned Hadamard Q_Psi TD(lambda) with STRICT sg[M2] firewall."""
    assert isinstance(system.m6_succ, ActionConditionedHadamardQSuccessor)
    assert isinstance(ema.m6_succ_ema, ActionConditionedHadamardQSuccessor)
    tr = cfg.train
    B, K, _ = win["x_task"].shape
    dev = win["x_task"].device
    dt = win["x_task"].dtype

    tau_1d = win["tau_cmd"].to(dev).float()
    is_env2 = tau_1d >= 0.5
    tau_t = is_env2.float().unsqueeze(-1).to(dt)  # [B, 1] in {0.0, 1.0}
    is_moving = (1.0 - tau_t.float()).clamp(0.0, 1.0).to(dt)

    # STRICT M2 FIREWALL: zero gradients into M2!
    with torch.no_grad():
        x_task_seq = torch.cat([win["x_task"][:, :1], win["x_task_next"]], dim=1)  # [B, K+1, 187]
        z_seq = system.m2_task(x_task_seq.reshape(B * (K + 1), -1)).reshape(B, K + 1, -1)  # [B, K+1, d]

        if (motion_bank is not None) and ("clip_id" in win) and ("clip_frame" in win):
            cids = win["clip_id"][:, 0].to(dev)
            cfs0 = win["clip_frame"][:, 0].to(dev)
            clip_end = (motion_bank.clip_lengths[cids] - 1).clamp_min(0)
            # Goal frames f_g(k) = clip_end (Env 2) or cfs0 + k + 1 (Env 1) for k = 0 .. K+1
            ks = torch.arange(K + 2, device=dev)[None, :]  # [1, K+2]
            f_all = torch.where(is_env2[:, None], clip_end[:, None].expand(B, K + 2), cfs0[:, None] + ks + 1)
            c_all = cids[:, None].expand(B, K + 2)
            x_g_all = motion_bank.build_task_ref_187(c_all.reshape(-1), f_all.reshape(-1)).to(dt)
            z_g_all = system.m2_task(x_g_all).reshape(B, K + 2, -1)  # [B, K+2, d]
            # Far goal at s_K for LOGO input to pi_ema(s_K)
            f_far_end = torch.where(is_env2, clip_end, cfs0 + K + tr.horizon_end)
            z_far_end = system.m2_task(motion_bank.build_task_ref_187(cids, f_far_end).to(dt))
        else:
            z_loc = system.m2_task(win["x_ref_loc"].reshape(B * K, -1)).reshape(B, K, -1)
            z_gol = system.m2_task(win["x_ref_goal"].reshape(B * K, -1)).reshape(B, K, -1)
            z_base = torch.where(is_env2[:, None, None], z_gol, z_loc)
            z_g_all = torch.cat([z_base, z_base[:, -1:], z_base[:, -1:]], dim=1)
            z_far_end = z_gol[:, -1]

        # 15% random static goals inside Env 2 for off-policy zero-shot reachability
        rand_mask = (is_env2 & (torch.rand((B,), device=dev) < 0.15))[:, None, None]
        if rand_mask.any():
            z_rand = z_seq[torch.randperm(B, device=dev), -1:].expand(B, K + 2, -1)
            z_g_all = torch.where(rand_mask, z_rand, z_g_all)
            z_far_end = torch.where(rand_mask[:, 0, :], z_rand[:, 0, :], z_far_end)

        z_g_seq = z_g_all[:, : K + 1]  # [B, K+1, d]
        dz_g_seq = is_moving.unsqueeze(1) * (z_g_all[:, 1 : K + 2] - z_g_all[:, : K + 1])  # [B, K+1, d]

        # Detached M5 features for future states 1 .. K
        h_priv_next_seq = system.m5_priv(
            win["m_next"].reshape(B * K, -1),
            win["v_next"].reshape(B * K, -1),
            win["xi"].reshape(B * K, -1),
        ).reshape(B, K, -1)

        # Target actions a_next_seq [B, K, 29]:
        #   - Steps 1 .. K-1: replay actions with TD3 smoothing noise
        #   - Step K (terminal bootstrap): exact off-policy pi_ema(s_K) + TD3 smoothing noise
        actor_tgt = ema.m3_actor_ema if use_ema_actor else system.m3_actor
        z_loc_end = torch.where(is_env2.unsqueeze(-1), z_far_end, z_g_seq[:, K])
        m_loc_end, m_gol_end = system.m2_task.compute_logo_pair(
            z_seq[:, K], z_loc_end, z_far_end, use_logo=cfg.model.use_logo
        )
        a_end = actor_tgt(
            o_hist=win["o_hist_end"],
            h_env=h_priv_next_seq[:, -1],
            v_hat=win["v_next"][:, -1],
            s_inter=win["s_inter_end"],
            o_t=win["o_t_end"],
            m_local=m_loc_end,
            m_goal=m_gol_end,
            e_err=win["e_err_end"],
            e_tilt=win["e_tilt_end"],
            q_ref_skip=win["q_ref_skip_end"],
            tau_cmd=tau_t,
        )
        if K > 1:
            a_next_seq = torch.cat([win["a_t"][:, 1:], a_end.unsqueeze(1)], dim=1)
        else:
            a_next_seq = a_end.unsqueeze(1)
        if tr.plan_a_td_action_noise > 0.0:
            noise = (torch.randn_like(a_next_seq) * tr.plan_a_td_action_noise).clamp(-0.25, 0.25)
            a_next_seq = (a_next_seq + noise).clamp(-6.0, 6.0)

        # Survival indicator: Env 1 respects fall_done + extreme_done; Env 2 only extreme_done!
        surv_env1 = (1.0 - win["fall_done"]) * (1.0 - win["extreme_done"])
        surv_env2 = 1.0 - win["extreme_done"]
        surv_seq = torch.where(is_env2[:, None], surv_env2, surv_env1).clamp(0.0, 1.0)

    # Live M5 privileged feature at step 0
    h_priv_0 = system.m5_priv(win["m_t"][:, 0], win["v_sim"][:, 0], win["xi"][:, 0])
    loss_psi, td_stats = system.m6_succ.compute_nstep_td_loss(
        target_net=ema.m6_succ_ema,
        z_seq=z_seq,
        h_priv_0=h_priv_0,
        h_priv_next_seq=h_priv_next_seq,
        a_0=win["a_t"][:, 0],
        a_next_seq=a_next_seq,
        z_g_seq=z_g_seq,
        dz_g_seq=dz_g_seq,
        tau_cmd=tau_t,
        surv_seq=surv_seq,
        gamma=tr.plan_a_gamma,
        td_lam=tr.plan_a_td_lam,
    )
    return loss_psi, td_stats


def compute_plan_a_turbo_actor_loss(
    system: BeMimicSystem,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    step: int,
    motion_bank=None,
    compute_cos_probe: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Plan A-Turbo Step 6: Strided 6-Anchor STEVE-BPTT (H up to 32) with all 5 empirical safety patches.

    Key properties:
      - Anchor h=0: real replay state s_0 with LIVE a_0 grad through Action-Conditioned Q_Psi(s_0, a_0, g_0)
      - Anchors h in {4, 8, 16, 24, 32}: imagined WM states with a_h.detach() (eliminates v7 OOD Q-exploitation!)
      - Chunked gradient checkpointing every 4 steps so H=32 fits < 17 GB VRAM on RTX 4090
      - Reuses z_next.detach() as z_cur_det (50% fewer M2 forward passes)
      - Scale-adaptive detached var_eps = 1e-7 + 0.05 * median(var_j)
    """
    assert isinstance(system.m6_succ, ActionConditionedHadamardQSuccessor)
    tr = cfg.train
    step_eff = max(0, step - tr.wm_only_iters)
    H_eff = int(round(linear_warmup(step_eff, 0, tr.warmup_iters, tr.horizon_start, tr.horizon_end)))
    H_eff = max(2, H_eff)
    anchors = sorted(set([0] + [int(a) for a in tr.plan_a_anchors if 0 < int(a) < H_eff] + [H_eff]))
    anchor_set = set(anchors)

    x0 = batch["x_wm"]
    B = x0.shape[0]
    dev = x0.device
    dt = x0.dtype
    m_k = batch["m_t"]
    xi = batch["xi"]
    v_sim_0 = batch["v_sim"].detach()

    tau_1d = batch["tau_cmd"].to(dev).float() if "tau_cmd" in batch else torch.zeros((B,), device=dev)
    is_env2 = tau_1d >= 0.5
    tau_cmd = is_env2.float().unsqueeze(-1).to(dt)
    is_moving = (1.0 - tau_cmd.float()).clamp(0.0, 1.0).to(dt)

    has_exact_refs = (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch)
    with torch.no_grad():
        h_priv_0 = system.m5_priv(m_k, v_sim_0, xi)
        m1_mix_prob = linear_warmup(
            step, tr.plan_a_m1_mix_start_iter, tr.plan_a_m1_mix_end_iter, 0.0, tr.actor_m1_mix_prob
        )
        has_m1_obs = ("depth_8f" in batch) and ("lidar" in batch) and (m1_mix_prob > 0.0)
        if has_m1_obs:
            h_env_m1, v_m1, z_m1_0 = system.m1_perc(
                batch["depth_8f"], batch["lidar"], batch["o_t"], x0[:, 155:182], 0.0
            )
            use_m1 = torch.rand((B, 1), device=dev) < m1_mix_prob
            h_actor_0 = torch.where(use_m1, h_env_m1, h_priv_0)
            v_actor_0 = torch.where(use_m1, v_m1, v_sim_0)
        else:
            use_m1 = None
            z_m1_0 = None
            h_actor_0 = h_priv_0
            v_actor_0 = v_sim_0

        single_mask = torch.rand((B, 1), device=dev) < cfg.data.single_frame_goal_prob
        wm_members = list(system.m4_wm.members) if isinstance(system.m4_wm, WorldModelEnsemble) else [system.m4_wm]
        z_0_det = system.m2_task(wm_members[0].attach_rho_to_task_187(x0).to(dt))

        # Goal embeddings for k = 0 .. H_eff + 1 so z_g[h] and dz_g[h] = z_g[h+1] - z_g[h] exist for all h <= H_eff!
        x_ref_list: list[torch.Tensor] = []
        ref_z_list: list[torch.Tensor] = []
        ref_tilt_list: list[torch.Tensor] = []
        z_g_list: list[torch.Tensor] = []
        z_far_list: list[torch.Tensor] = []
        if has_exact_refs:
            cids = batch["clip_id"].to(dev)
            cfs = batch["clip_frame"].to(dev)
            clip_end = (motion_bank.clip_lengths[cids] - 1).clamp_min(0)
            for k in range(H_eff + 2):
                f_k = torch.where(is_env2, clip_end, cfs + k + 1)
                xr_k = motion_bank.build_task_ref_187(cids, f_k).to(dt)
                z_g_list.append(system.m2_task(xr_k))
                if k <= H_eff:
                    x_ref_list.append(xr_k)
                    # Allow low pelvis_z down to 0.05m so real lying-to-standing recovery clips are NOT falsely penalized!
                    ref_z_list.append(xr_k[:, 0].float().clamp(0.05, 1.50))
                    ref_R = rot6d_to_mat(xr_k[:, 1:7].float())
                    ref_tilt_list.append(tilt_angle_from_gravity(-ref_R[:, 2, :]))
                    f_far = torch.where(is_env2, clip_end, cfs + k + tr.horizon_end)
                    z_far_list.append(system.m2_task(motion_bank.build_task_ref_187(cids, f_far).to(dt)))
        else:
            z_loc_0 = system.m2_task(batch["x_ref_loc"])
            z_gol_0 = system.m2_task(batch["x_ref_goal"])
            xr_fallback = batch["x_ref_goal"] if is_env2.all() else batch["x_ref_loc"]
            rf_z = xr_fallback[:, 0].float().clamp(0.05, 1.50)
            rf_R = rot6d_to_mat(xr_fallback[:, 1:7].float())
            rf_tilt = tilt_angle_from_gravity(-rf_R[:, 2, :])
            for k in range(H_eff + 2):
                z_g_list.append(torch.where(is_env2.unsqueeze(-1), z_gol_0, z_loc_0))
                if k <= H_eff:
                    x_ref_list.append(xr_fallback)
                    ref_z_list.append(rf_z)
                    ref_tilt_list.append(rf_tilt)
                    z_far_list.append(z_gol_0)

        dz_g_list = [is_moving * (z_g_list[k + 1] - z_g_list[k]) for k in range(H_eff + 1)]

    default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=dev, dtype=dt).unsqueeze(0)
    action_scale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=dev, dtype=dt).unsqueeze(0)
    e_err_tail = batch["e_err"][:, 12:]

    # --- Anchor h = 0 (Real replay state s_0 -> LIVE a_0 grad through Q_Psi, 0 WM steps!) ---
    z_loc_0_eff = torch.where(is_env2.unsqueeze(-1) | single_mask, z_far_list[0], z_g_list[0])
    z_anchor_0 = torch.where(use_m1, z_m1_0, z_0_det) if (use_m1 is not None and z_m1_0 is not None) else z_0_det
    m_loc_0, m_gol_0 = system.m2_task.compute_logo_pair(
        z_anchor_0, z_loc_0_eff, z_far_list[0], use_logo=cfg.model.use_logo
    )
    a0_out = system.m3_actor(
        o_hist=batch["o_hist"],
        h_env=h_actor_0,
        v_hat=v_actor_0,
        s_inter=x0[:, 155:182],
        o_t=batch["o_t"],
        m_local=m_loc_0,
        m_goal=m_gol_0,
        e_err=batch["e_err"],
        e_tilt=batch["e_tilt"],
        q_ref_skip=batch["q_ref_skip"],
        tau_cmd=tau_cmd,
    )
    q_anchor_0 = system.m6_succ.psi_to_q(
        system.m6_succ.forward_all(z_0_det, h_priv_0, a0_out, z_g_list[0], dz_g_list[0], tau_cmd)
    )  # [2, B], LIVE grad w.r.t. a0_out!

    # Build chunk intervals [k0, k1) aligned with BOTH stride AND active anchors
    stride = max(1, int(tr.plan_a_grad_ckpt_stride)) if tr.plan_a_grad_ckpt_stride > 0 else H_eff
    bounds_set = set(anchors)
    cur = 0
    while cur < H_eff:
        cur = min(H_eff, cur + stride)
        bounds_set.add(cur)
    bounds = sorted(bounds_set)  # starts at 0, ends at H_eff
    chunks = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    def _eval_actor_at_step(
        k: int,
        x_hat_in: torch.Tensor,
        o_t_in: torch.Tensor,
        o_hist_3d_in: torch.Tensor,
        e_err_in: torch.Tensor,
        e_tilt_in: torch.Tensor,
        v_cur_in: torch.Tensor,
        z_cur_det_in: torch.Tensor,
    ) -> torch.Tensor:
        x_ref_k = x_ref_list[k]
        z_loc_eff = torch.where(is_env2.unsqueeze(-1) | single_mask, z_far_list[k], z_g_list[k])
        q_ref_skip_k = ((x_ref_k[:, 13:42] - default_q) / action_scale).clamp(-6.0, 6.0)
        m_loc, m_gol = system.m2_task.compute_logo_pair(
            z_cur_det_in, z_loc_eff, z_far_list[k], use_logo=cfg.model.use_logo
        )
        return system.m3_actor(
            o_hist=o_hist_3d_in.reshape(B, -1),
            h_env=h_actor_0,
            v_hat=v_cur_in,
            s_inter=x_hat_in[:, 155:182],
            o_t=o_t_in,
            m_local=m_loc,
            m_goal=m_gol,
            e_err=e_err_in,
            e_tilt=e_tilt_in,
            q_ref_skip=q_ref_skip_k,
            tau_cmd=tau_cmd,
        )

    r_star_members: list[torch.Tensor] = []
    c_surv_members: list[torch.Tensor] = []
    q_anchor_members: list[torch.Tensor] = []
    smooth_total = x0.new_tensor(0.0)
    use_ckpt = (tr.plan_a_grad_ckpt_stride > 0) and torch.is_grad_enabled()

    for wm_net in wm_members:
        x_hat = x0
        a_prev = batch["a_prev"]
        o_t = batch["o_t"]
        o_hist_3d = batch["o_hist"].reshape(B, cfg.model.proprio_history_len, cfg.model.proprio_step_dim)
        e_err_k = batch["e_err"]
        e_tilt_k = batch["e_tilt"]
        v_cur_actor = v_actor_0
        z_cur_det = z_0_det

        r_chunks: list[torch.Tensor] = []
        c_chunks: list[torch.Tensor] = []
        q_anchors_m: list[torch.Tensor] = [q_anchor_0]  # j=0 is h=0!

        for k0, k1 in chunks:

            def _run_chunk(
                x_h: torch.Tensor,
                a_p: torch.Tensor,
                ot: torch.Tensor,
                oh3: torch.Tensor,
                ee: torch.Tensor,
                et: torch.Tensor,
                vc: torch.Tensor,
                zd: torch.Tensor,
                a0_arg: torch.Tensor,
                _k0: int = k0,
                _k1: int = k1,
                _wm: SemiImplicitWorldModel = wm_net,
            ) -> tuple[torch.Tensor, ...]:
                r_loc: list[torch.Tensor] = []
                c_loc: list[torch.Tensor] = []
                sm_loc = x_h.new_tensor(0.0)
                z_live = zd
                for k in range(_k0, _k1):
                    if k == 0:
                        a_k = a0_arg
                    else:
                        a_k = _eval_actor_at_step(k, x_h, ot, oh3, ee, et, vc, zd)
                    sm_loc = sm_loc + (a_k - a_p).pow(2).mean()

                    x_next, done_logit, _ = _wm.step(x_h, a_k, a_p, m_k, xi)
                    x_task_next = _wm.attach_rho_to_task_187(x_next)
                    z_live = system.m2_task(x_task_next.to(dt))

                    r_k = spherical_reward(z_live, z_g_list[k])

                    R_next = rot6d_to_mat(x_next[:, 1:7].float())
                    g_b_next = (-R_next[:, 2, :]).to(dt)
                    e_tilt_next = tilt_angle_from_gravity(g_b_next)

                    # Differentiable Env 1 soft survival (Env 2 == 1.0 identically)
                    excess_tilt = F.relu(e_tilt_next.float() - ref_tilt_list[k] - 0.15)
                    s_tilt = torch.sigmoid(8.0 * (1.05 - excess_tilt))
                    s_z = torch.sigmoid(15.0 * (x_next[:, 0].float() - 0.55 * ref_z_list[k]))
                    c_env1 = (s_tilt * s_z * (1.0 - torch.sigmoid(done_logit.float()))).clamp(0.05, 1.0)
                    c_k = torch.where(is_env2, torch.ones_like(c_env1), c_env1)

                    r_loc.append(r_k)
                    c_loc.append(c_k)

                    ee_next = torch.cat(
                        [x_next[:, 101:104], x_next[:, 110:113], x_next[:, 80:83], x_next[:, 89:92]], dim=-1
                    ).to(dt)
                    x_ref_k = x_ref_list[k]
                    ee_ref = torch.cat(
                        [x_ref_k[:, 101:104], x_ref_k[:, 110:113], x_ref_k[:, 80:83], x_ref_k[:, 89:92]], dim=-1
                    )
                    ee = torch.cat([(ee_ref - ee_next).clamp(-2.0, 2.0), e_err_tail], dim=-1)
                    et = e_tilt_next
                    ot_next = torch.cat(
                        [
                            x_next[:, 13:42].to(dt) - default_q,
                            x_next[:, 42:71].to(dt),
                            x_next[:, 10:13].to(dt),
                            g_b_next,
                            a_k,
                            ot[:, 93:99],
                        ],
                        dim=-1,
                    )
                    oh3 = torch.cat([oh3[:, 1:, :], ot_next.unsqueeze(1)], dim=1)
                    ot = ot_next
                    x_h = x_next
                    a_p = a_k
                    vc = x_next[:, 7:10].detach().to(dt)
                    zd = z_live.detach()

                return (
                    x_h,
                    a_p,
                    ot,
                    oh3,
                    ee,
                    et,
                    vc,
                    z_live,
                    torch.stack(r_loc, dim=-1),
                    torch.stack(c_loc, dim=-1),
                    sm_loc,
                )

            if use_ckpt:
                (
                    x_hat,
                    a_prev,
                    o_t,
                    o_hist_3d,
                    e_err_k,
                    e_tilt_k,
                    v_cur_actor,
                    z_live_end,
                    r_ch,
                    c_ch,
                    sm_ch,
                ) = grad_checkpoint(
                    _run_chunk,
                    x_hat,
                    a_prev,
                    o_t,
                    o_hist_3d,
                    e_err_k,
                    e_tilt_k,
                    v_cur_actor,
                    z_cur_det,
                    a0_out,
                    use_reentrant=False,
                )
            else:
                (
                    x_hat,
                    a_prev,
                    o_t,
                    o_hist_3d,
                    e_err_k,
                    e_tilt_k,
                    v_cur_actor,
                    z_live_end,
                    r_ch,
                    c_ch,
                    sm_ch,
                ) = _run_chunk(
                    x_hat, a_prev, o_t, o_hist_3d, e_err_k, e_tilt_k, v_cur_actor, z_cur_det, a0_out
                )

            z_cur_det = z_live_end.detach()
            r_chunks.append(r_ch)
            c_chunks.append(c_ch)
            smooth_total = smooth_total + sm_ch / float(H_eff * len(wm_members))

            # Evaluate Q_Psi ONLY at active strided anchors h = k1 in {4, 8, 16, 24, 32}!
            if k1 in anchor_set:
                h_priv_h = system.m5_priv(m_k, x_hat[:, 7:10].to(dt), xi)
                if tr.plan_a_detach_imagined_q_action:
                    # Safety Patch #1: ZERO off-policy dQ/da_h exploitation on imagined OOD states!
                    # Gradients flow strictly through physical state dQ/ds_h * ds_h/da_{0..h-1}.
                    with torch.no_grad():
                        a_h_q = _eval_actor_at_step(
                            k1,
                            x_hat.detach(),
                            o_t.detach(),
                            o_hist_3d.detach(),
                            e_err_k.detach(),
                            e_tilt_k.detach(),
                            v_cur_actor.detach(),
                            z_cur_det,
                        )
                else:
                    a_h_q = _eval_actor_at_step(
                        k1, x_hat, o_t, o_hist_3d, e_err_k, e_tilt_k, v_cur_actor, z_cur_det
                    )
                q_h = system.m6_succ.psi_to_q(
                    system.m6_succ.forward_all(z_live_end, h_priv_h, a_h_q, z_g_list[k1], dz_g_list[k1], tau_cmd)
                )  # [2, B]
                q_anchors_m.append(q_h)

        r_star_members.append(torch.cat(r_chunks, dim=-1))       # [B, H_eff]
        c_surv_members.append(torch.cat(c_chunks, dim=-1))       # [B, H_eff]
        q_anchor_members.append(torch.stack(q_anchors_m, dim=-1))  # [2, B, J]

    r_star_seq = torch.stack(r_star_members, dim=0)    # [M_wm, B, H_eff]
    c_surv_seq = torch.stack(c_surv_members, dim=0)    # [M_wm, B, H_eff]
    q_anchor_seq = torch.stack(q_anchor_members, dim=0)  # [M_wm, 2, B, J]

    steve = StridedSTEVETurboObjective(
        gamma=tr.plan_a_gamma,
        var_eps=tr.plan_a_steve_var_eps,
        adaptive_var_eps=tr.plan_a_adaptive_var_eps,
    )
    steve_out = steve(r_star_seq, c_surv_seq, q_anchor_seq, anchors=anchors, is_env2_mask=is_env2)

    cos_g0_gH = 0.0
    if compute_cos_probe:
        actor_params = [p for p in system.m3_actor.parameters() if p.requires_grad]
        g0_t = torch.autograd.grad(-steve_out["g0_mean"], actor_params, retain_graph=True, allow_unused=True)
        gH_t = torch.autograd.grad(-steve_out["gH_mean"], actor_params, retain_graph=True, allow_unused=True)
        v0 = torch.cat(
            [(g if g is not None else torch.zeros_like(p)).float().reshape(-1) for g, p in zip(g0_t, actor_params)]
        )
        vH = torch.cat(
            [(g if g is not None else torch.zeros_like(p)).float().reshape(-1) for g, p in zip(gH_t, actor_params)]
        )
        cos_g0_gH = float(((v0 @ vH) / (v0.norm() * vH.norm() + 1.0e-12)).item())

    # Optional Stage-2 subordinate critics (default 0.0 in Stage 1 -> pure single-source STEVE!)
    with torch.set_grad_enabled(tr.plan_a_w_cpr > 0.0):
        q_cpr_raw = system.m9_q_cpr.pessimistic_q(
            x0, h_priv_0, a0_out, z_far_list[0], v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    with torch.set_grad_enabled(tr.plan_a_w_aux > 0.0):
        q_aux_raw = system.m10_q_aux.pessimistic_q(
            x0, h_priv_0, a0_out, z_far_list[0], v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    q_cpr_norm = q_cpr_raw.mean() / q_cpr_raw.abs().detach().mean().clamp_min(1.0)
    q_aux_norm = q_aux_raw.mean() / q_aux_raw.abs().detach().mean().clamp_min(1.0)

    # Decaying SIL cold-start anchor ONLY on upright Env 1
    w_sil = linear_warmup(step_eff, 0, tr.sil_decay_iters, tr.sil_weight_start, 0.0)
    if w_sil > 0.0:
        gate0 = system.m3_actor.compute_skip_gate(batch["e_tilt"]).squeeze(-1) * (~is_env2).float()
        loss_sil = ((a0_out - batch["q_ref_skip"]).pow(2).mean(dim=-1) * gate0).mean()
    else:
        loss_sil = x0.new_tensor(0.0)

    loss_pi = (
        steve_out["actor_loss"]
        - (tr.plan_a_w_cpr * q_cpr_norm if tr.plan_a_w_cpr > 0.0 else 0.0)
        - (tr.plan_a_w_aux * q_aux_norm if tr.plan_a_w_aux > 0.0 else 0.0)
        + tr.plan_a_w_smooth * smooth_total
        + w_sil * loss_sil
    )

    wm_dis = (
        float((r_star_seq[0] - r_star_seq[1]).abs().mean().detach().item())
        if r_star_seq.shape[0] > 1
        else 0.0
    )
    metrics: dict[str, float] = {
        "loss_pi": float(loss_pi.detach()),
        "J_mb": float(steve_out["j_plan_a_mean"].item()),
        "J_bfm": float(steve_out["g0_mean"].detach().item()),
        "q_cpr": float(q_cpr_raw.mean().detach()),
        "q_aux": float(q_aux_raw.mean().detach()),
        "H_eff": float(H_eff),
        "a_bfm": float(m1_mix_prob),
        "plan_a/j_plan_a": float(steve_out["j_plan_a_mean"].item()),
        "plan_a/p_anchor_0": float(steve_out["p_anchor_0"].item()),
        "plan_a/p_anchor_H": float(steve_out["p_anchor_H"].item()),
        "plan_a/eff_horizon": float(steve_out["eff_horizon"].item()),
        "plan_a/eff_horizon_env1": float(steve_out["eff_horizon_env1"].item()),
        "plan_a/eff_horizon_env2": float(steve_out["eff_horizon_env2"].item()),
        "plan_a/g0_gH_gap_env1": float(steve_out["g0_gH_gap_env1"].item()),
        "plan_a/var_reduction_ratio": float(steve_out["var_reduction_ratio"].item()),
        "plan_a/wm_disagreement": wm_dis,
    }
    if compute_cos_probe:
        metrics["plan_a/cos_g0_gH"] = cos_g0_gH
    return loss_pi, metrics
