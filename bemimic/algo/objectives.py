"""All BeMimic Step-0 training loss functions (WM, BFM+LOGO, CPR+WGAN-GP, AUX, Actor BPTT, M1 Distill)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.envs.g1_constants import G1_ACTION_SCALE_DEFAULT, G1_DEFAULT_JOINT_POS
from bemimic.models import BeMimicSystem
from bemimic.utils.math3d import rot6d_to_mat, tilt_angle_from_gravity
from bemimic.utils.running_stats import RunningMeanStd


def linear_warmup(step: int, start_step: int, end_step: int, start_val: float, end_val: float) -> float:
    if step <= start_step:
        return start_val
    if step >= end_step:
        return end_val
    u = (step - start_step) / float(max(1, end_step - start_step))
    return start_val + u * (end_val - start_val)


def cosine_anneal(step: int, total_steps: int, start_val: float, end_val: float) -> float:
    u = min(1.0, max(0.0, step / float(max(1, total_steps))))
    return end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * u))


def compute_wm_loss(
    system: BeMimicSystem,
    win: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """k-step autoregressive semi-implicit World Model loss (M4) in residual-RMS-normalized units."""
    # Keep M4 input normalizer & 1-step residual RMS synced on clean windows
    system.m4_wm.update_normalizers(
        win["x_wm"], win["x_wm_next"], win["a_t"], win["a_prev"], win["m_t"], win["xi"]
    )
    B, K, D = win["x_wm"].shape
    x_hat = win["x_wm"][:, 0]
    a_prev = win["a_prev"][:, 0]
    mse_total = x_hat.new_tensor(0.0)
    bce_total = x_hat.new_tensor(0.0)
    rms = system.m4_wm.delta_rms.unsqueeze(0).clamp_min(1.0e-3)

    w_sum = 0.0
    for k in range(K):
        a_k = win["a_t"][:, k]
        m_k = win["m_t"][:, k]
        xi_k = win["xi"][:, k]
        x_next_pred, done_logit, _ = system.m4_wm.step(x_hat, a_k, a_prev, m_k, xi_k)
        x_target = win["x_wm_next"][:, k]
        # SmoothL1 (Huber) in residual-RMS units: never vanishes like hard clamp, never explodes on outliers!
        wk = 0.9 ** k
        step_loss = F.smooth_l1_loss(x_next_pred / rms, x_target / rms, beta=2.0)
        mse_total = mse_total + wk * step_loss
        bce_total = bce_total + wk * F.binary_cross_entropy_with_logits(done_logit, win["extreme_done"][:, k])
        w_sum += wk
        x_hat = x_next_pred
        a_prev = a_k

    loss_mse = mse_total / float(w_sum)
    loss_bce = bce_total / float(w_sum)
    loss = loss_mse + 0.1 * loss_bce
    return loss, {"wm_mse": float(loss_mse.detach()), "wm_bce": float(loss_bce.detach())}


def compute_orth_loss(z: torch.Tensor, radius: float = 16.0) -> torch.Tensor:
    """Off-diagonal covariance orthogonality penalty preventing hypersphere collapse."""
    B, D = z.shape
    u = z / radius  # unit vectors on S^{D-1}
    cov = (u.T @ u) / float(max(1, B))
    eye = torch.eye(D, device=z.device, dtype=z.dtype) / float(D)
    return (cov - eye).pow(2).sum()


def compute_repr_and_bfm_loss(
    system: BeMimicSystem,
    ema: ThreeWayEMA,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    step: int,
    motion_bank=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Joint M2 task encoder + M5 priv encoder + M6 Plan-C Sliding-Goal BFM successor + M7 readout losses."""
    tr = cfg.train
    B = batch["x_task"].shape[0]
    dev = batch["x_task"].device
    z_t = system.m2_task(batch["x_task"])
    tau_1d = batch["tau_cmd"].to(dev) if "tau_cmd" in batch else torch.full((B,), 0.01, device=dev)
    tau_t = tau_1d.unsqueeze(-1)
    is_env2 = tau_1d >= 0.5

    with torch.no_grad():
        z_next = system.m2_task(batch["x_task_next"])
        # Plan C Surgery ①: Sliding-Goal Bellman Equation!
        # - Env 1 (Tracking, tau=0.01): z_g_t = E(ref[t+H]), z_g_next = E(ref[t+1+H]) slides forward!
        # - Env 2 (Recovery, tau=1.00): z_g_t == z_g_next == E(ref[clip_end]) stays static terminal goal!
        if (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch):
            cids = batch["clip_id"].to(dev)
            cfs = batch["clip_frame"].to(dev)
            clip_end = (motion_bank.clip_lengths[cids] - 1).clamp_min(0)
            f_goal_t = torch.where(is_env2, clip_end, cfs + tr.horizon_end)
            f_goal_nxt = torch.where(is_env2, clip_end, cfs + 1 + tr.horizon_end)
            z_g_ref_t = system.m2_task(motion_bank.build_task_ref_187(cids, f_goal_t).to(z_t.dtype))
            z_g_ref_nxt = system.m2_task(motion_bank.build_task_ref_187(cids, f_goal_nxt).to(z_t.dtype))
        else:
            z_g_ref_t = system.m2_task(batch["x_ref_goal"])
            z_g_ref_nxt = z_g_ref_t

        # Keep 30% in-batch random static goals for off-policy reachability coverage
        perm = torch.randperm(B, device=dev)
        z_goal_rand = z_next[perm]
        use_ref = (torch.rand((B, 1), device=dev) < 0.70)
        z_g_t = torch.where(use_ref, z_g_ref_t, z_goal_rand).detach()
        z_g_next = torch.where(use_ref, z_g_ref_nxt, z_goal_rand).detach()
        tau_eff = torch.where(use_ref, tau_t, torch.ones_like(tau_t))

    h_priv_t = system.m5_priv(batch["m_t"], batch["v_sim"], batch["xi"])
    with torch.no_grad():
        h_priv_next = system.m5_priv(batch["m_next"], batch["v_next"], batch["xi"])

    # Dynamics consistency L_D: predict next state through frozen WM and align on sphere
    with torch.no_grad():
        x_pred, _, _ = system.m4_wm.step(
            batch["x_wm"], batch["a_t"], batch["a_prev"], batch["m_t"], batch["xi"]
        )
        x_pred_task = system.m4_wm.attach_rho_to_task_187(x_pred)
    z_pred = system.m2_task(x_pred_task)
    loss_d = F.mse_loss(z_pred, z_next.detach())

    # Plan C Sliding-Goal Bellman TD: y_S = (1 - gamma_t) * z_t + gamma_t * S_ema(z_next, h_next, z_g_next, tau_next)
    # Env 1 uses fall_done so S_xi distinguishes standing vs fallen; Env 2 uses extreme_done for full lying->standup!
    done_bfm = torch.where(is_env2, batch["extreme_done"], batch.get("fall_done", batch["extreme_done"]))
    gamma_t = tr.gamma * (1.0 - done_bfm).unsqueeze(-1)
    with torch.no_grad():
        s_next_ema = ema.m6_succ_ema.forward_mean(z_next, h_priv_next, z_g_next, tau_eff)
        y_s = (1.0 - gamma_t) * z_t.detach() + gamma_t * s_next_ema

    s_preds = system.m6_succ.forward_all(z_t, h_priv_t, z_g_t, tau_eff)
    loss_s = sum(F.mse_loss(sp, y_s) for sp in s_preds) / float(len(s_preds))

    loss_orth = compute_orth_loss(z_t, radius=cfg.model.sphere_radius)
    wrist_pred, root_pred = system.m7_readout(z_t)
    loss_wrist = F.mse_loss(wrist_pred, batch["wrist_30"])
    loss_root = F.mse_loss(root_pred, batch["rho"])

    lam_d = cosine_anneal(step, tr.total_iters, tr.lam_d_start, tr.lam_d_end)
    loss_total = (
        lam_d * loss_d
        + loss_s
        + tr.lam_orth * loss_orth
        + tr.lam_wrist * loss_wrist
        + tr.lam_root * loss_root
    )
    metrics = {
        "loss_s": float(loss_s.detach()),
        "loss_d": float(loss_d.detach()),
        "loss_orth": float(loss_orth.detach()),
        "loss_wrist": float(loss_wrist.detach()),
        "lam_d": lam_d,
    }
    return loss_total, loss_s.detach(), metrics


def compute_cpr_and_aux_losses(
    system: BeMimicSystem,
    ema: ThreeWayEMA,
    batch: dict[str, torch.Tensor],
    expert_batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    aux_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """M8 CPR Discriminator (BCE + WGAN-GP) and M9/M10 off-policy TD critics."""
    tr = cfg.train
    B = batch["x_wm"].shape[0]

    # --- 1. M8 CPR Discriminator ---
    with torch.no_grad():
        z_pol = system.m2_task(batch["x_task"])
        z_exp = system.m2_task(expert_batch["x_task_187"])
    x_exp = torch.cat([expert_batch["x_body_155"], expert_batch["s_inter_27"]], dim=-1)
    x_pol = batch["x_wm"]

    logit_exp = system.m8_disc(x_exp, z_exp)
    logit_pol = system.m8_disc(x_pol, z_pol)
    loss_bce = F.binary_cross_entropy_with_logits(logit_exp, torch.ones_like(logit_exp)) + F.binary_cross_entropy_with_logits(
        logit_pol, torch.zeros_like(logit_pol)
    )

    # WGAN-GP gradient penalty (lambda_gp = 10)
    eps_u = torch.rand((B, 1), device=x_pol.device)
    x_interp = (eps_u * x_exp + (1.0 - eps_u) * x_pol).detach().requires_grad_(True)
    z_interp = (eps_u * z_exp + (1.0 - eps_u) * z_pol).detach().requires_grad_(True)
    d_interp = system.m8_disc(x_interp, z_interp)
    grads = torch.autograd.grad(
        outputs=d_interp.sum(),
        inputs=(x_interp, z_interp),
        create_graph=True,
        retain_graph=True,
    )
    grad_flat = torch.cat([grads[0], grads[1]], dim=-1)
    gp = (torch.linalg.vector_norm(grad_flat, dim=-1) - 1.0).pow(2).mean()
    loss_disc = loss_bce + tr.wgan_gp_lambda * gp

    # --- 2. M9 Q_CPR and M10 Q_AUX off-policy TD (grounded on real simulator rewards!) ---
    with torch.no_grad():
        r_cpr = 2.0 * torch.tanh(system.m8_disc.style_reward(x_pol, z_pol) / 2.0)
        # Plan A (aux_only=True): M10 models pure 6-dim hardware safety reward r_aux (std-normalized scale)
        # Legacy/Plan C: M10 models r_mb + 0.05 * r_aux
        r_aux_grounded = batch["r_aux"] if aux_only else (batch["r_mb"] + 0.05 * batch["r_aux"])
        z_g = system.m2_task(batch["x_ref_goal"])
        h_priv = system.m5_priv(batch["m_t"], batch["v_sim"], batch["xi"])
        h_priv_next = system.m5_priv(batch["m_next"], batch["v_next"], batch["xi"])
        # Next action under EMA actor with TD3 target policy smoothing
        m_loc_n, m_gol_n = system.m2_task.compute_logo_pair(
            z_pol, z_g, z_g, use_logo=cfg.model.use_logo
        )
        tau_c = batch["tau_cmd"].unsqueeze(-1) if "tau_cmd" in batch else torch.full((B, 1), 0.01, device=x_pol.device)
        a_next_raw = ema.m3_actor_ema(
            o_hist=batch["o_hist"],
            h_env=h_priv_next,
            v_hat=batch["v_next"],
            s_inter=batch["x_wm_next"][:, 155:182],
            o_t=batch["o_t"],
            m_local=m_loc_n,
            m_goal=m_gol_n,
            e_err=batch["e_err"],
            e_tilt=batch["e_tilt"],
            q_ref_skip=batch["q_ref_skip"],
            tau_cmd=tau_c,
        )
        noise = (torch.randn_like(a_next_raw) * 0.1).clamp(-0.25, 0.25)
        a_next = (a_next_raw + noise).clamp(-6.0, 6.0)
        not_done_ext = 1.0 - batch["extreme_done"]
        # Mark Phase-1 fall resets as terminal in M10 value targets so V(s_H) strongly prefers upright states!
        not_done_val = 1.0 - batch.get("fall_done", batch["extreme_done"])
        y_cpr = r_cpr + tr.gamma * not_done_ext * ema.m9_q_cpr_ema.pessimistic_q(
            batch["x_wm_next"], h_priv_next, a_next, z_g, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_c
        )
        y_aux = r_aux_grounded + tr.gamma * not_done_val * ema.m10_q_aux_ema.pessimistic_q(
            batch["x_wm_next"], h_priv_next, a_next, z_g, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_c
        )

    cpr_preds = system.m9_q_cpr.forward_all(x_pol, h_priv, batch["a_t"], z_g, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_c)
    aux_preds = system.m10_q_aux.forward_all(x_pol, h_priv, batch["a_t"], z_g, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_c)
    loss_qcpr = sum(F.smooth_l1_loss(p, y_cpr, beta=2.0) for p in cpr_preds) / float(len(cpr_preds))
    loss_qaux = sum(F.smooth_l1_loss(p, y_aux, beta=2.0) for p in aux_preds) / float(len(aux_preds))
    loss_critics = loss_qcpr + loss_qaux

    metrics = {
        "loss_disc": float(loss_disc.detach()),
        "loss_qcpr": float(loss_qcpr.detach()),
        "loss_qaux": float(loss_qaux.detach()),
        "r_cpr_mean": float(r_cpr.mean().detach()),
        "r_aux_mean": float(r_aux_grounded.mean().detach()),
    }
    return loss_disc, loss_critics, metrics


def compute_actor_step0_loss(
    system: BeMimicSystem,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    step: int,
    rms_mb: RunningMeanStd,
    rms_bfm: RunningMeanStd,
    motion_bank=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step-0 Full-Horizon Fusion + Exact Ref Horizon + Terminal V(s_H) Bootstrap + LOGO + Gated ref_skip.

    Supports ablation modes:
      - ``step0``:     injects BFM at every k = 0..H-1 with geometric decay lambda^k / Z_BFM
      - ``tail_only``: injects BFM only at k = H-1 (no k=0 0-hop gradient highway)
      - ``h1``:        H = 1 BeJEPA-style one-step imagination
    """
    tr = cfg.train
    step_eff = max(0, step - tr.wm_only_iters)
    H_eff = int(round(linear_warmup(step_eff, 0, tr.warmup_iters, tr.horizon_start, tr.horizon_end)))
    H_eff = max(1, H_eff)
    if tr.bfm_mode == "h1":
        H_eff = 1
    a_bfm = linear_warmup(step_eff, 0, tr.warmup_iters, tr.alpha_bfm_start, tr.alpha_bfm_end)

    gamma = tr.gamma
    lam = tr.bfm_lam
    Z_bfm = sum(lam ** k for k in range(H_eff))

    x_hat = batch["x_wm"]
    a_prev = batch["a_prev"]
    o_hist = batch["o_hist"]
    o_t = batch["o_t"]
    e_err = batch["e_err"]
    e_tilt = batch["e_tilt"]
    q_ref_skip = batch["q_ref_skip"]
    m_k = batch["m_t"]
    xi = batch["xi"]
    v_hat = batch["v_sim"].detach()
    has_exact_refs = (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch)
    if has_exact_refs:
        clip_ids = batch["clip_id"].to(x_hat.device)
        clip_frames = batch["clip_frame"].to(x_hat.device)

    with torch.no_grad():
        h_priv_0 = system.m5_priv(m_k, v_hat, xi)
        # Mix real M1 (h_env, v_hat, z_tilde) with M5 h_priv (default 75% M1) to eliminate train/deploy perception gap!
        has_m1_obs = ("depth_8f" in batch) and ("lidar" in batch)
        if has_m1_obs:
            h_env_m1, v_m1, z_m1_0 = system.m1_perc(batch["depth_8f"], batch["lidar"], o_t, x_hat[:, 155:182], 0.0)
            use_m1 = torch.rand((x_hat.shape[0], 1), device=x_hat.device) < tr.actor_m1_mix_prob
            h_actor_0 = torch.where(use_m1, h_env_m1, h_priv_0)
            v_actor_0 = torch.where(use_m1, v_m1, v_hat)
        else:
            use_m1 = None
            z_m1_0 = None
            h_actor_0 = h_priv_0
            v_actor_0 = v_hat
        z_loc_0 = system.m2_task(batch["x_ref_loc"])
        z_gol_0 = system.m2_task(batch["x_ref_goal"])
        # 50% single-frame goal mode (z_loc == z_gol) matching design Section 5
        single_mask = (torch.rand((x_hat.shape[0], 1), device=x_hat.device) < cfg.data.single_frame_goal_prob)

    c_hat = torch.ones((x_hat.shape[0],), device=x_hat.device, dtype=torch.float32)
    # Start-state gating for analytic soft_termination:
    # ON for trajectories starting upright (prevents falling/squatting), OFF for trajectories starting fallen/lying (Stage-2 recovery)
    is_fallen_t0 = (e_tilt > 0.85) | ((batch["x_ref_loc"][:, 0] - x_hat[:, 0]) > 0.25)
    use_soft_term = (~is_fallen_t0).float() if tr.use_soft_termination else torch.zeros_like(c_hat)
    mb_return = torch.zeros((x_hat.shape[0],), device=x_hat.device, dtype=torch.float32)
    J_bfm = x_hat.new_tensor(0.0)
    smooth_pen = x_hat.new_tensor(0.0)
    upright_res_pen = x_hat.new_tensor(0.0)
    a0_out: torch.Tensor | None = None
    default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=x_hat.device, dtype=x_hat.dtype).unsqueeze(0)
    action_scale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=x_hat.device, dtype=x_hat.dtype).unsqueeze(0)
    o_hist_3d = o_hist.reshape(x_hat.shape[0], cfg.model.proprio_history_len, cfg.model.proprio_step_dim)
    e_tilt_k = e_tilt
    e_err_k = e_err
    v_cur_actor = v_actor_0

    for k in range(H_eff):
        if has_exact_refs:
            with torch.no_grad():
                x_ref_k = motion_bank.build_task_ref_187(clip_ids, clip_frames + k + 1).to(x_hat.dtype)
                x_ref_gol_k = motion_bank.build_task_ref_187(clip_ids, clip_frames + k + tr.horizon_end).to(x_hat.dtype)
                z_loc_k = system.m2_task(x_ref_k)
                z_gol_k = system.m2_task(x_ref_gol_k)
        else:
            frac_k = float(k) / float(max(1, H_eff - 1))
            x_ref_k = (1.0 - frac_k) * batch["x_ref_loc"] + frac_k * batch["x_ref_goal"]
            z_loc_k = z_loc_0
            z_gol_k = z_gol_0
        z_loc_eff = torch.where(single_mask, z_gol_k, z_loc_k)

        q_ref_skip_k = (
            q_ref_skip
            if k == 0
            else ((x_ref_k[:, 13:42] - default_q) / action_scale).clamp(-6.0, 6.0)
        )
        x_task_hat = system.m4_wm.attach_rho_to_task_187(x_hat)
        z_cur = system.m2_task(x_task_hat)
        z_anchor = torch.where(use_m1, z_m1_0, z_cur.detach()) if (k == 0 and use_m1 is not None and z_m1_0 is not None) else z_cur.detach()
        m_loc, m_gol = system.m2_task.compute_logo_pair(
            z_anchor, z_loc_eff, z_gol_k, use_logo=cfg.model.use_logo
        )
        a_k = system.m3_actor(
            o_hist=o_hist_3d.reshape(x_hat.shape[0], -1),
            h_env=h_actor_0,
            v_hat=v_cur_actor,
            s_inter=x_hat[:, 155:182],
            o_t=o_t,
            m_local=m_loc,
            m_goal=m_gol,
            e_err=e_err_k,
            e_tilt=e_tilt_k,
            q_ref_skip=q_ref_skip_k,
        )
        if k == 0:
            a0_out = a_k
        smooth_pen = smooth_pen + (a_k - a_prev).pow(2).mean() / float(H_eff)
        gate_k = system.m3_actor.compute_skip_gate(e_tilt_k)
        res_k = a_k - gate_k * q_ref_skip_k
        upright_res_pen = upright_res_pen + (gate_k * res_k.pow(2)).mean() / float(H_eff)

        x_next, done_logit, _ = system.m4_wm.step(x_hat, a_k, a_prev, m_k, xi)
        d_hat = torch.sigmoid(done_logit)
        r_mb_k = system.m4_wm.differentiable_mb_reward(x_next, x_ref_k).float()
        mb_return = mb_return + c_hat * (gamma ** k) * r_mb_k

        inject_bfm = (a_bfm > 0.0) and ((tr.bfm_mode != "tail_only") or (k == H_eff - 1))
        if inject_bfm:
            z_nxt = system.m2_task(system.m4_wm.attach_rho_to_task_187(x_next))
            h_priv_nxt = system.m5_priv(m_k, x_next[:, 7:10].detach(), xi)
            q_loc = system.m6_succ.pessimistic_q(z_cur, z_nxt, h_priv_nxt, z_loc_eff, gamma=gamma)
            q_gol = system.m6_succ.pessimistic_q(z_cur, z_nxt, h_priv_nxt, z_gol_k, gamma=gamma)
            q_bfm_k = tr.logo_local_weight * q_loc + tr.logo_global_weight * q_gol
            rms_bfm.update(q_bfm_k)
            # min_std=1.0 prevents amplifying tiny converged BFM noise 7..20x!
            q_bfm_norm = rms_bfm.normalize(q_bfm_k, center=True, clip=4.0, min_std=tr.bfm_rms_min_std)
            w_k = 1.0 if tr.bfm_mode == "tail_only" else (lam ** k / Z_bfm)
            J_bfm = J_bfm + (c_hat * w_k * q_bfm_norm).mean()

        # Differentiably evolve imagined proprio o_t, history o_hist_3d, e_tilt_k, and key EE pos error in e_err_k
        R_next = rot6d_to_mat(x_next[:, 1:7].float())
        g_b_next = (-R_next[:, 2, :]).to(x_next.dtype)
        e_tilt_k = tilt_angle_from_gravity(g_b_next)
        # Analytic differentiable soft termination for standing-start trajectories (preserves intentional backflips via ref_tilt)
        if tr.use_soft_termination:
            with torch.no_grad():
                R_ref_k = rot6d_to_mat(x_ref_k[:, 1:7].float())
                ref_tilt_k = torch.acos(R_ref_k[:, 2, 2].clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6))
            tilt_excess = torch.relu(e_tilt_k.float() - ref_tilt_k)
            h_err_k = (x_next[:, 0].float() - x_ref_k[:, 0].float()).abs()
            p_fall_h = torch.sigmoid((h_err_k - 0.28) * 30.0)
            p_fall_t = torch.sigmoid((tilt_excess - 0.85) * 12.0)
            p_soft_fall = torch.maximum(p_fall_h, p_fall_t) * use_soft_term
            d_eff = torch.clamp(d_hat.float() + (1.0 - d_hat.float()) * p_soft_fall, 0.0, 1.0)
        else:
            d_eff = d_hat.float()
        ee_next = torch.cat(
            [x_next[:, 101:104], x_next[:, 110:113], x_next[:, 80:83], x_next[:, 89:92]], dim=-1
        )
        ee_ref = torch.cat(
            [x_ref_k[:, 101:104], x_ref_k[:, 110:113], x_ref_k[:, 80:83], x_ref_k[:, 89:92]], dim=-1
        )
        e_err_k = torch.cat([(ee_ref - ee_next).clamp(-2.0, 2.0), e_err[:, 12:]], dim=-1)
        o_t_next = torch.cat(
            [
                x_next[:, 13:42] - default_q,
                x_next[:, 42:71],
                x_next[:, 10:13],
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
        c_hat = c_hat * (1.0 - d_eff).clamp(0.0, 1.0)
        v_cur_actor = x_next[:, 7:10].detach()

    # Terminal Infinite-Horizon Value Bootstrap V(s_H) via frozen M10 (real-physics grounded critic!)
    # Eliminates short-horizon myopia: G_H = (1 - gamma) * [sum_{k<H} gamma^k r_k + gamma^H V(s_H)]
    if has_exact_refs:
        with torch.no_grad():
            x_ref_H = motion_bank.build_task_ref_187(clip_ids, clip_frames + H_eff + 1).to(x_hat.dtype)
            x_ref_gol_H = motion_bank.build_task_ref_187(clip_ids, clip_frames + H_eff + tr.horizon_end).to(x_hat.dtype)
            z_loc_H = system.m2_task(x_ref_H)
            z_gol_H = system.m2_task(x_ref_gol_H)
    else:
        x_ref_H = batch["x_ref_goal"]
        z_loc_H = z_gol_0
        z_gol_H = z_gol_0
    z_loc_H_eff = torch.where(single_mask, z_gol_H, z_loc_H)
    q_ref_skip_H = ((x_ref_H[:, 13:42] - default_q) / action_scale).clamp(-6.0, 6.0)
    z_H = system.m2_task(system.m4_wm.attach_rho_to_task_187(x_hat))
    m_loc_H, m_gol_H = system.m2_task.compute_logo_pair(z_H.detach(), z_loc_H_eff, z_gol_H, use_logo=cfg.model.use_logo)
    a_H = system.m3_actor(
        o_hist=o_hist_3d.reshape(x_hat.shape[0], -1),
        h_env=h_actor_0,
        v_hat=v_cur_actor,
        s_inter=x_hat[:, 155:182],
        o_t=o_t,
        m_local=m_loc_H,
        m_goal=m_gol_H,
        e_err=e_err_k,
        e_tilt=e_tilt_k,
        q_ref_skip=q_ref_skip_H,
    )
    h_priv_H = system.m5_priv(m_k, x_hat[:, 7:10].detach(), xi)
    v_H = system.m10_q_aux.pessimistic_q(
        x_hat, h_priv_H, a_H, z_gol_H, v_clip_raw=cfg.optim.v_clip_raw
    ).float().clamp(-5.0, 80.0)
    # Exact Bellman-consistent discounted return in per-step r_mb units
    G_H = (1.0 - gamma) * (mb_return + c_hat * (gamma ** H_eff) * v_H)
    rms_mb.update(G_H)
    J_mb = rms_mb.normalize(G_H, center=False, clip=4.0, min_std=0.25).mean()

    assert a0_out is not None
    # Regularizers evaluated at k=0 real state s_0 (disabled when weight == 0.0 so misaligned k=0 critic grads never interfere)
    with torch.set_grad_enabled(tr.w_cpr > 0.0):
        q_cpr_raw = system.m9_q_cpr.pessimistic_q(batch["x_wm"], h_priv_0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw)
    with torch.set_grad_enabled(tr.w_aux > 0.0):
        q_aux_raw = system.m10_q_aux.pessimistic_q(batch["x_wm"], h_priv_0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw)
    q_cpr = q_cpr_raw.mean()
    q_aux = q_aux_raw.mean()
    q_cpr_norm = q_cpr / q_cpr_raw.abs().detach().mean().clamp_min(1.0)
    q_aux_norm = q_aux / q_aux_raw.abs().detach().mean().clamp_min(1.0)

    # Decaying Self-Imitation Learning (SIL) cold-start anchored on reference posture
    w_sil = linear_warmup(step_eff, 0, tr.sil_decay_iters, tr.sil_weight_start, 0.0)
    if w_sil > 0.0:
        sil_target = batch["q_ref_skip"]
        gate0 = system.m3_actor.compute_skip_gate(e_tilt).squeeze(-1)
        loss_sil = ((a0_out - sil_target).pow(2).mean(dim=-1) * gate0).mean()
    else:
        loss_sil = x_hat.new_tensor(0.0)

    cpr_term = (tr.w_cpr * q_cpr_norm) if tr.w_cpr > 0.0 else x_hat.new_tensor(0.0)
    aux_term = (tr.w_aux * q_aux_norm) if tr.w_aux > 0.0 else x_hat.new_tensor(0.0)
    bfm_term = (a_bfm * J_bfm) if a_bfm > 0.0 else x_hat.new_tensor(0.0)
    loss_pi = (
        -(tr.alpha_mb * J_mb + bfm_term)
        - (cpr_term + aux_term)
        + tr.w_smooth * smooth_pen
        + tr.w_upright_res * upright_res_pen
        + w_sil * loss_sil
    )
    metrics = {
        "loss_pi": float(loss_pi.detach()),
        "J_mb": float(J_mb.detach()),
        "J_bfm": float(J_bfm.detach()),
        "v_H": float(v_H.mean().detach()),
        "c_hat_end": float(c_hat.mean().detach()),
        "q_cpr": float(q_cpr.detach()),
        "q_aux": float(q_aux.detach()),
        "H_eff": float(H_eff),
        "a_bfm": float(a_bfm),
    }
    return loss_pi, metrics


def compute_actor_plan_c_env_loss(
    system: BeMimicSystem,
    ema: ThreeWayEMA,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    step: int,
    is_recovery_env: bool,
    motion_bank=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Plan C (v9): Normalized Potential Advantage Shaping (Delta-Phi) + Sliding-Goal + tau_cmd.

    - Env 1 (is_recovery_env=False, tau=0.01): sliding target z_{g,k} -> z_{g,k+1}, ref_skip active, soft_termination ON.
    - Env 2 (is_recovery_env=True,  tau=1.00): static standing goal z_g, ref_skip zeroed, soft_termination OFF.
    - Potential shaping: Delta-Phi_k = gamma * c_{k+1} * Phi(s_{k+1}, z_{g,k+1}) - sg[c_k * Phi(s_k, z_{g,k})]
      strips 200+ static baseline AND avoids telescoping cancellation of intermediate steps k=0..H-1!
    """
    tr = cfg.train
    step_eff = max(0, step - tr.wm_only_iters)
    H_eff = int(round(linear_warmup(step_eff, 0, tr.warmup_iters, tr.horizon_start, tr.horizon_end)))
    H_eff = max(1, H_eff)
    if tr.bfm_mode == "h1":
        H_eff = 1

    gamma = tr.gamma
    lam = tr.bfm_lam
    Z_mb = (1.0 - (gamma ** H_eff)) / max(1.0e-6, 1.0 - gamma)
    Z_bfm = (1.0 - (lam ** H_eff)) / max(1.0e-6, 1.0 - lam)

    x_hat = batch["x_wm"]
    B = x_hat.shape[0]
    dev = x_hat.device
    a_prev = batch["a_prev"]
    o_hist = batch["o_hist"]
    o_t = batch["o_t"]
    e_err = batch["e_err"]
    e_tilt = batch["e_tilt"]
    q_ref_skip = batch["q_ref_skip"]
    m_k = batch["m_t"]
    xi = batch["xi"]
    v_hat = batch["v_sim"].detach()

    tau_val = 1.0 if is_recovery_env else 0.01
    tau_cmd = torch.full((B, 1), tau_val, device=dev, dtype=x_hat.dtype)

    has_exact_refs = (motion_bank is not None) and ("clip_id" in batch) and ("clip_frame" in batch)
    if has_exact_refs:
        clip_ids = batch["clip_id"].to(dev)
        clip_frames = batch["clip_frame"].to(dev)
        clip_ends = (motion_bank.clip_lengths[clip_ids] - 1).clamp_min(0)
        if is_recovery_env:
            with torch.no_grad():
                x_ref_static = motion_bank.build_task_ref_187(clip_ids, clip_ends).to(x_hat.dtype)
                z_gol_static = system.m2_task(x_ref_static)

    with torch.no_grad():
        h_priv_0 = system.m5_priv(m_k, v_hat, xi)
        has_m1_obs = ("depth_8f" in batch) and ("lidar" in batch)
        if has_m1_obs:
            h_env_m1, v_m1, z_m1_0 = system.m1_perc(batch["depth_8f"], batch["lidar"], o_t, x_hat[:, 155:182], 0.0)
            use_m1 = torch.rand((B, 1), device=dev) < tr.actor_m1_mix_prob
            h_actor_0 = torch.where(use_m1, h_env_m1, h_priv_0)
            v_actor_0 = torch.where(use_m1, v_m1, v_hat)
        else:
            use_m1 = None
            z_m1_0 = None
            h_actor_0 = h_priv_0
            v_actor_0 = v_hat
        z_loc_0 = system.m2_task(batch["x_ref_loc"])
        z_gol_0 = z_gol_static if (has_exact_refs and is_recovery_env) else system.m2_task(batch["x_ref_goal"])
        single_mask = (torch.rand((B, 1), device=dev) < cfg.data.single_frame_goal_prob)

    c_hat = torch.ones((B,), device=dev, dtype=torch.float32)
    # Soft termination ON only for Env 1 standing starts; OFF for Env 2 recovery/lying starts!
    is_fallen_t0 = (e_tilt > 0.85) | ((batch["x_ref_loc"][:, 0] - x_hat[:, 0]) > 0.25)
    use_soft_term = (
        torch.zeros_like(c_hat)
        if (is_recovery_env or not tr.use_soft_termination)
        else (~is_fallen_t0).float()
    )

    J_mb_vec = torch.zeros((B,), device=dev, dtype=torch.float32)
    J_dphi_vec = torch.zeros((B,), device=dev, dtype=torch.float32)
    smooth_pen = x_hat.new_tensor(0.0)
    delta_logs: list[torch.Tensor] = []
    a0_out: torch.Tensor | None = None

    default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=dev, dtype=x_hat.dtype).unsqueeze(0)
    action_scale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=dev, dtype=x_hat.dtype).unsqueeze(0)
    o_hist_3d = o_hist.reshape(B, cfg.model.proprio_history_len, cfg.model.proprio_step_dim)
    e_tilt_k = e_tilt
    e_err_k = e_err
    v_cur_actor = v_actor_0
    h_priv_cur = h_priv_0

    for k in range(H_eff):
        if has_exact_refs:
            with torch.no_grad():
                if is_recovery_env:
                    # Env 2: static upright terminal standing target
                    x_ref_k = x_ref_static
                    z_loc_k = z_gol_static
                    z_gol_k = z_gol_static
                    z_gol_next = z_gol_static
                else:
                    # Env 1: sliding target sequence z_{g,k} -> z_{g,k+1}
                    x_ref_k = motion_bank.build_task_ref_187(clip_ids, clip_frames + k + 1).to(x_hat.dtype)
                    x_ref_gol_k = motion_bank.build_task_ref_187(clip_ids, clip_frames + k + tr.horizon_end).to(x_hat.dtype)
                    x_ref_gol_nxt = motion_bank.build_task_ref_187(clip_ids, clip_frames + k + 1 + tr.horizon_end).to(x_hat.dtype)
                    z_loc_k = system.m2_task(x_ref_k)
                    z_gol_k = system.m2_task(x_ref_gol_k)
                    z_gol_next = system.m2_task(x_ref_gol_nxt)
        else:
            x_ref_k = batch["x_ref_goal"] if is_recovery_env else batch["x_ref_loc"]
            z_loc_k = z_gol_0 if is_recovery_env else z_loc_0
            z_gol_k = z_gol_0
            z_gol_next = z_gol_0

        z_loc_eff = z_gol_k if is_recovery_env else torch.where(single_mask, z_gol_k, z_loc_k)
        q_ref_skip_k = (
            q_ref_skip
            if k == 0
            else ((x_ref_k[:, 13:42] - default_q) / action_scale).clamp(-6.0, 6.0)
        )
        x_task_hat = system.m4_wm.attach_rho_to_task_187(x_hat)
        z_cur = system.m2_task(x_task_hat)
        z_anchor = (
            torch.where(use_m1, z_m1_0, z_cur.detach())
            if (k == 0 and use_m1 is not None and z_m1_0 is not None)
            else z_cur.detach()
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
        if k == 0:
            a0_out = a_k
        smooth_pen = smooth_pen + (a_k - a_prev).pow(2).mean() / float(H_eff)

        x_next, done_logit, _ = system.m4_wm.step(x_hat, a_k, a_prev, m_k, xi)
        d_hat = torch.sigmoid(done_logit).float()
        r_mb_k = system.m4_wm.differentiable_mb_reward(x_next, x_ref_k).float()

        R_next = rot6d_to_mat(x_next[:, 1:7].float())
        g_b_next = (-R_next[:, 2, :]).to(x_next.dtype)
        e_tilt_k = tilt_angle_from_gravity(g_b_next)
        if (not is_recovery_env) and tr.use_soft_termination:
            with torch.no_grad():
                R_ref_k = rot6d_to_mat(x_ref_k[:, 1:7].float())
                ref_tilt_k = torch.acos(R_ref_k[:, 2, 2].clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6))
            tilt_excess = torch.relu(e_tilt_k.float() - ref_tilt_k)
            h_err_k = (x_next[:, 0].float() - x_ref_k[:, 0].float()).abs()
            p_fall_h = torch.sigmoid((h_err_k - 0.28) * 30.0)
            p_fall_t = torch.sigmoid((tilt_excess - 0.85) * 12.0)
            p_soft_fall = torch.maximum(p_fall_h, p_fall_t) * use_soft_term
            d_eff = torch.clamp(d_hat + (1.0 - d_hat) * p_soft_fall, 0.0, 1.0)
        else:
            d_eff = d_hat
        c_next = c_hat * (1.0 - d_eff).clamp(0.0, 1.0)

        # Plan C Core: Normalized BFM Potential Advantage Delta-Phi_k in [-1, 1] (zero baseline, non-cancelling!)
        z_next = system.m2_task(system.m4_wm.attach_rho_to_task_187(x_next))
        h_priv_nxt = system.m5_priv(m_k, x_next[:, 7:10].detach(), xi)
        with torch.no_grad():
            phi_cur = ema.m6_succ_ema.normalized_potential(z_cur.detach(), h_priv_cur, z_gol_k, tau_cmd).float()
        phi_nxt = ema.m6_succ_ema.normalized_potential(z_next, h_priv_nxt, z_gol_next, tau_cmd).float()
        delta_phi = gamma * c_next * phi_nxt - (c_hat * phi_cur).detach()
        delta_logs.append(delta_phi.detach())

        J_mb_vec = J_mb_vec + c_hat * ((gamma ** k) / Z_mb) * r_mb_k
        J_dphi_vec = J_dphi_vec + ((lam ** k) / Z_bfm) * delta_phi

        ee_next = torch.cat(
            [x_next[:, 101:104], x_next[:, 110:113], x_next[:, 80:83], x_next[:, 89:92]], dim=-1
        )
        ee_ref = torch.cat(
            [x_ref_k[:, 101:104], x_ref_k[:, 110:113], x_ref_k[:, 80:83], x_ref_k[:, 89:92]], dim=-1
        )
        e_err_k = torch.cat([(ee_ref - ee_next).clamp(-2.0, 2.0), e_err[:, 12:]], dim=-1)
        o_t_next = torch.cat(
            [
                x_next[:, 13:42] - default_q,
                x_next[:, 42:71],
                x_next[:, 10:13],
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
        c_hat = c_next
        h_priv_cur = h_priv_nxt
        v_cur_actor = x_next[:, 7:10].detach()

    assert a0_out is not None
    # Gentle 0-hop style/safety regularizers (0.005 each, strictly scale-normalized so zero Q-exploitation!)
    with torch.set_grad_enabled(tr.plan_c_reg_cpr > 0.0):
        q_cpr_raw = system.m9_q_cpr.pessimistic_q(
            batch["x_wm"], h_priv_0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    with torch.set_grad_enabled(tr.plan_c_reg_aux > 0.0):
        q_aux_raw = system.m10_q_aux.pessimistic_q(
            batch["x_wm"], h_priv_0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw, tau_cmd=tau_cmd
        )
    q_cpr_norm = q_cpr_raw.mean() / q_cpr_raw.abs().detach().mean().clamp_min(1.0)
    q_aux_norm = q_aux_raw.mean() / q_aux_raw.abs().detach().mean().clamp_min(1.0)
    reg = (
        (tr.plan_c_reg_cpr * q_cpr_norm if tr.plan_c_reg_cpr > 0.0 else x_hat.new_tensor(0.0))
        + (tr.plan_c_reg_aux * q_aux_norm if tr.plan_c_reg_aux > 0.0 else x_hat.new_tensor(0.0))
    )

    # Decaying SIL cold-start anchor ONLY on upright Env 1
    w_sil = 0.0 if is_recovery_env else linear_warmup(step_eff, 0, tr.sil_decay_iters, tr.sil_weight_start, 0.0)
    if w_sil > 0.0:
        gate0 = system.m3_actor.compute_skip_gate(e_tilt).squeeze(-1)
        loss_sil = ((a0_out - batch["q_ref_skip"]).pow(2).mean(dim=-1) * gate0).mean()
    else:
        loss_sil = x_hat.new_tensor(0.0)

    J_mb_mean = J_mb_vec.mean()
    J_dphi_mean = J_dphi_vec.mean()
    loss = -(J_mb_mean + tr.plan_c_beta_bfm * J_dphi_mean) - reg + tr.w_smooth * smooth_pen + w_sil * loss_sil
    dphi_std = float(torch.stack(delta_logs).std().item()) if delta_logs else 0.0
    return loss, {
        "J_mb": float(J_mb_mean.detach()),
        "J_dphi": float(J_dphi_mean.detach()),
        "delta_phi_std": dphi_std,
        "c_hat_end": float(c_hat.mean().detach()),
        "q_cpr": float(q_cpr_raw.mean().detach()),
        "q_aux": float(q_aux_raw.mean().detach()),
        "H_eff": float(H_eff),
    }


def compute_perception_distill_loss(
    system: BeMimicSystem,
    batch: dict[str, torch.Tensor],
    cfg: BeMimicConfig,
    ema: ThreeWayEMA | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Step-0 online distillation of M1 (Depth + LiDAR -> h_priv + v_sim + ObsZ + DAgger action alignment)."""
    s_inter = batch["s_inter"] if "s_inter" in batch else batch["x_wm"][:, 155:182]
    with torch.no_grad():
        h_priv = system.m5_priv(batch["m_t"], batch["v_sim"], batch["xi"])
        z_true = system.m2_task(batch["x_task"])

    h_env, v_hat, z_tilde = system.m1_perc(
        depth_8f=batch["depth_8f"],
        lidar_103=batch["lidar"],
        o_t=batch["o_t"],
        s_inter=s_inter,
        modality_dropout_prob=cfg.env.depth_dropout_prob,
    )
    loss_env = F.mse_loss(h_env, h_priv)
    loss_vel = F.mse_loss(v_hat, batch["v_sim"])
    loss_obsz = F.mse_loss(z_tilde, z_true)

    # DAgger action-matching loss: push gradients through frozen M3_ema directly into M1 (h_env, v_hat, z_tilde)
    use_dagger = (
        (ema is not None)
        and (cfg.train.w_dagger > 0.0)
        and ("o_hist" in batch)
        and ("x_ref_loc" in batch)
        and ("x_ref_goal" in batch)
    )
    if use_dagger:
        assert ema is not None
        tau_d = batch["tau_cmd"].unsqueeze(-1) if "tau_cmd" in batch else None
        with torch.no_grad():
            z_loc = system.m2_task(batch["x_ref_loc"])
            z_gol = system.m2_task(batch["x_ref_goal"])
            single_mask = (
                torch.rand((h_env.shape[0], 1), device=h_env.device) < cfg.data.single_frame_goal_prob
            )
            z_loc_eff = torch.where(single_mask, z_gol, z_loc)
            m_loc_t, m_gol_t = system.m2_task.compute_logo_pair(
                z_true, z_loc_eff, z_gol, use_logo=cfg.model.use_logo
            )
            a_teacher = ema.m3_actor_ema(
                o_hist=batch["o_hist"],
                h_env=h_priv,
                v_hat=batch["v_sim"],
                s_inter=s_inter,
                o_t=batch["o_t"],
                m_local=m_loc_t,
                m_goal=m_gol_t,
                e_err=batch["e_err"],
                e_tilt=batch["e_tilt"],
                q_ref_skip=batch["q_ref_skip"],
                tau_cmd=tau_d,
            )
        m_loc_s, m_gol_s = system.m2_task.compute_logo_pair(
            z_tilde, z_loc_eff, z_gol, use_logo=cfg.model.use_logo
        )
        a_student = ema.m3_actor_ema(
            o_hist=batch["o_hist"],
            h_env=h_env,
            v_hat=v_hat,
            s_inter=s_inter,
            o_t=batch["o_t"],
            m_local=m_loc_s,
            m_goal=m_gol_s,
            e_err=batch["e_err"],
            e_tilt=batch["e_tilt"],
            q_ref_skip=batch["q_ref_skip"],
            tau_cmd=tau_d,
        )
        loss_dagger = F.mse_loss(a_student, a_teacher)
        loss = 0.5 * loss_env + loss_vel + 0.25 * loss_obsz + cfg.train.w_dagger * loss_dagger
    else:
        loss_dagger = h_env.new_tensor(0.0)
        loss = loss_env + loss_vel + 0.25 * loss_obsz

    return loss, {
        "perc_env": float(loss_env.detach()),
        "perc_vel": float(loss_vel.detach()),
        "perc_obsz": float(loss_obsz.detach()),
        "perc_dagger": float(loss_dagger.detach()),
    }
