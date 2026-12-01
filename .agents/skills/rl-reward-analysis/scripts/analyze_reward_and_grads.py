#!/usr/bin/env python3
"""Read-only RL reward & Actor gradient contribution analyzer for BeMimic checkpoints.

Decomposes:
  1. Per-skill env r_MB sub-rewards, 6-dim r_aux safety penalties, posture (pelvis_z, tilt),
     and WM differentiable_mb_reward bias.
  2. Exact M3 Actor parameter L2 gradient norms (raw AND effective post-RMS-normalization using
     the checkpoint's actual rms_mb / rms_bfm buffers) and cosine alignment against J_mb.
  3. Critic M10 V(s_H) clip-saturation rate and automatic Red-Flag diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import (
    G1_ACTION_SCALE_DEFAULT,
    G1_DEFAULT_JOINT_POS,
    IDX_L_ANKLE,
    IDX_L_WRIST,
    IDX_PELVIS,
    IDX_R_ANKLE,
    IDX_R_WRIST,
    IDX_TORSO,
)
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem
from bemimic.utils.math3d import quat_apply_inv, rot6d_to_mat, so3_log_from_quats, tilt_angle_from_gravity


def load_system_and_stats(
    cfg: BeMimicConfig,
    ckpt_path: Path,
    device: str,
    use_ema: bool = True,
) -> tuple[BeMimicSystem, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sys = BeMimicSystem(cfg.model).to(device).eval()
    sys.load_state_dict(ckpt["system"])
    if use_ema and "ema" in ckpt:
        ema = ThreeWayEMA(sys, cfg.optim).to(device).eval()
        ema.load_state_dict(ckpt["ema"])
        sys.m1_perc.load_state_dict(ema.m1_perc_ema.state_dict())
        sys.m3_actor.load_state_dict(ema.m3_actor_ema.state_dict())
        sys.m6_succ.load_state_dict(ema.m6_succ_ema.state_dict())
        sys.m9_q_cpr.load_state_dict(ema.m9_q_cpr_ema.state_dict())
        sys.m10_q_aux.load_state_dict(ema.m10_q_aux_ema.state_dict())

    meta: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "step": int(ckpt.get("step", 0)),
        "total_env_steps": int(ckpt.get("total_env_steps", 0)),
        "weight_type": "EMA" if use_ema else "RAW",
        "m10_clip_range": list(sys.m10_q_aux.clip_range),
        "m9_clip_range": list(sys.m9_q_cpr.clip_range),
    }
    for key in ("rms_mb", "rms_bfm"):
        if key in ckpt:
            sd = ckpt[key]
            std = math.sqrt(float(sd["var"]) + 1e-8)
            meta[key] = {
                "mean": float(sd["mean"]),
                "std": std,
                "count": int(float(sd["count"])),
            }
        else:
            meta[key] = {"mean": 0.0, "std": 1.0, "count": 0}
    return sys, meta


@torch.no_grad()
def analyze_skill_rewards(
    env: G1WarpEnv,
    sys: BeMimicSystem,
    skill: str,
    use_m1: bool,
    rollout_steps: int,
    capture_step: int = 25,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    N = env.num_envs
    dev = env.device
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={skill: 1.0}, start_at_zero=True)
    obs = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=torch.zeros(N, dtype=torch.bool, device=dev))

    keys = [
        "r_q", "r_qd", "r_bp", "r_ee", "r_rz", "r_rot", "r_pose",
        "upright_cos", "h_ratio", "upright_gate", "r_bonus_cos", "r_bonus_h",
        "r_track", "r_mb_env", "r_mb_wm",
        "c_rate", "c_limit", "c_impact", "c_slip", "c_ankle", "c_stumble", "r_aux",
        "pelvis_z", "ref_z", "height_drop_m", "tilt_deg", "upright_strict_pct",
    ]
    sums = {k: 0.0 for k in keys}
    snap: dict[str, torch.Tensor] = {}
    gw = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(N, 3)

    for t in range(rollout_steps):
        if use_m1:
            h, v, zc = sys.m1_perc(obs["depth_8f"], obs["lidar"], obs["o_t"], obs["s_inter"], 0.0)
        else:
            h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
            v = obs["v_sim"]
            zc = sys.m2_task(obs["x_task"])
        zl = sys.m2_task(obs["x_ref_loc"])
        zg = sys.m2_task(obs["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(zc, zl, zg, use_logo=sys.cfg.use_logo)
        act = sys.m3_actor(
            obs["o_hist"], h, v, obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"]
        )
        if t == min(capture_step, rollout_steps - 1):
            snap = {k: v_.clone() for k, v_ in obs.items()}
            snap["prev_action"] = env.prev_action.clone()

        obs, r_mb_env, _, info = env.step(act)

        q = env.qpos[:, env.j_qpos_idx]
        qd = env.qvel[:, env.j_qvel_idx]
        bp = obs["body_pos_w"]
        bq = obs["body_quat_w"]
        ref_q, ref_qd, ref_bp, ref_bq = env._get_ref_kinematics(0)

        q_err = (q - ref_q).pow(2).mean(-1)
        qd_err = (qd - ref_qd).pow(2).mean(-1)
        rc = bp - bp[:, IDX_PELVIS : IDX_PELVIS + 1]
        rr = ref_bp - ref_bp[:, IDX_PELVIS : IDX_PELVIS + 1]
        bp_err = (rc - rr).pow(2).sum(-1).mean(-1)
        ee = (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)
        ee_err = (rc[:, ee] - rr[:, ee]).pow(2).sum(-1).mean(-1)
        rz_err = (bp[:, IDX_PELVIS, 2] - ref_bp[:, IDX_PELVIS, 2]).pow(2)
        rp = so3_log_from_quats(bq[:, IDX_PELVIS], ref_bq[:, IDX_PELVIS]).pow(2).sum(-1)
        rt = so3_log_from_quats(bq[:, IDX_TORSO], ref_bq[:, IDX_TORSO]).pow(2).sum(-1)

        gb = quat_apply_inv(bq[:, IDX_PELVIS], gw)
        ucos = (-gb[:, 2]).clamp(0.0, 1.0)
        pz = bp[:, IDX_PELVIS, 2]
        rz = ref_bp[:, IDX_PELVIS, 2]
        hr = (pz / rz.clamp_min(0.4)).clamp(0.0, 1.1)
        h_drop = torch.relu(rz - pz)
        h_gate = torch.exp(-12.0 * h_drop.pow(2))
        ug = (0.10 + 0.90 * ucos * hr.clamp(0.0, 1.0)) * h_gate

        rq = 0.26 * torch.exp(-4.0 * q_err)
        rqd = 0.08 * torch.exp(-0.15 * qd_err)
        rbp = 0.22 * torch.exp(-12.0 * bp_err)
        ree = 0.14 * torch.exp(-16.0 * ee_err)
        rrz = 0.18 * torch.exp(-10.0 * rz_err)
        rrot = 0.16 * torch.exp(-2.0 * (rp + rt))
        rpose = rq + rqd + rbp + ree + rrz + rrot
        r_b_cos = h_gate * 0.12 * ucos
        r_b_h = torch.zeros_like(r_b_cos)
        rtrack = ug * rpose + r_b_cos
        r_wm = sys.m4_wm.differentiable_mb_reward(obs["x_wm"], obs["x_ref_loc"])
        at = info["aux_terms"]
        up_strict = ((obs["e_tilt"] < 0.7) & (pz > 0.45)).float() * 100.0

        vals = {
            "r_q": rq, "r_qd": rqd, "r_bp": rbp, "r_ee": ree, "r_rz": rrz, "r_rot": rrot, "r_pose": rpose,
            "upright_cos": ucos, "h_ratio": hr, "upright_gate": ug,
            "r_bonus_cos": r_b_cos, "r_bonus_h": r_b_h,
            "r_track": rtrack, "r_mb_env": r_mb_env, "r_mb_wm": r_wm,
            "c_rate": -0.05 * at["c_rate"], "c_limit": -2.0 * at["c_limit"], "c_impact": -0.5 * at["c_impact"],
            "c_slip": -1.0 * at["c_slip"], "c_ankle": -0.5 * at["c_ankle"], "c_stumble": -1.0 * at["c_stumble"],
            "r_aux": info["r_aux"], "pelvis_z": pz, "ref_z": rz,
            "height_drop_m": (rz - pz).clamp_min(0.0), "tilt_deg": obs["e_tilt"] * 57.2958,
            "upright_strict_pct": up_strict,
        }
        for k, tensor in vals.items():
            sums[k] += float(tensor.mean().item()) / float(rollout_steps)

    sums["wm_minus_env_bias"] = sums["r_mb_wm"] - sums["r_track"]
    sums["free_bonus_share_pct"] = 100.0 * (sums["r_bonus_cos"] + sums["r_bonus_h"]) / max(1e-6, sums["r_track"])
    return {k: round(v, 4) for k, v in sums.items()}, snap


def analyze_actor_gradients(
    cfg: BeMimicConfig,
    env: G1WarpEnv,
    sys: BeMimicSystem,
    snap: dict[str, torch.Tensor],
    meta: dict[str, Any],
    use_m1: bool,
    horizon: int,
) -> dict[str, Any]:
    dev = env.device
    tr = cfg.train
    B = snap["x_wm"].shape[0]
    gamma = tr.gamma
    lam = tr.bfm_lam
    Z = sum(lam ** k for k in range(horizon))

    for mod in (sys.m1_perc, sys.m2_task, sys.m4_wm, sys.m5_priv, sys.m6_succ, sys.m9_q_cpr, sys.m10_q_aux):
        for p in mod.parameters():
            p.requires_grad_(False)
    for p in sys.m3_actor.parameters():
        p.requires_grad_(True)

    xh = snap["x_wm"]
    ap = snap["prev_action"]
    ot = snap["o_t"]
    oh = snap["o_hist"].reshape(B, cfg.model.proprio_history_len, cfg.model.proprio_step_dim)
    ee_k = snap["e_err"]
    et_k = snap["e_tilt"]
    m_k = snap["m_t"]
    xi = snap["xi"]
    default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=dev).unsqueeze(0)
    ascale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=dev).unsqueeze(0)

    with torch.no_grad():
        hp0 = sys.m5_priv(m_k, snap["v_sim"], xi)
        if use_m1:
            h_actor, v_cur, z_m1 = sys.m1_perc(snap["depth_8f"], snap["lidar"], ot, xh[:, 155:182], 0.0)
        else:
            h_actor, v_cur, z_m1 = hp0, snap["v_sim"], None
        z_gol_0 = sys.m2_task(snap["x_ref_goal"])

    c_hat = torch.ones(B, device=dev)
    use_soft_term = (~((et_k > 0.85) | ((snap["x_ref_loc"][:, 0] - xh[:, 0]) > 0.25))).float() if getattr(tr, "use_soft_termination", True) else torch.zeros(B, device=dev)
    mb_terms = {k: torch.zeros(B, device=dev) for k in ("q", "qd", "bp", "ee", "rot", "rz", "cos", "h", "total")}
    j_bfm = torch.tensor(0.0, device=dev)
    smooth = torch.tensor(0.0, device=dev)
    up_res = torch.tensor(0.0, device=dev)
    a0_out = None
    c_hat_end_mean = 1.0

    for k in range(horizon):
        with torch.no_grad():
            xref = env.bank.build_task_ref_187(snap["clip_id"], snap["clip_frame"] + k + 1)
            xgol = env.bank.build_task_ref_187(snap["clip_id"], snap["clip_frame"] + k + tr.horizon_end)
            zl = sys.m2_task(xref)
            zg = sys.m2_task(xgol)
        qskip = snap["q_ref_skip"] if k == 0 else ((xref[:, 13:42] - default_q) / ascale).clamp(-6.0, 6.0)
        zc = sys.m2_task(sys.m4_wm.attach_rho_to_task_187(xh))
        z_anc = z_m1 if (k == 0 and z_m1 is not None) else zc.detach()
        ml, mg = sys.m2_task.compute_logo_pair(z_anc, zl, zg, use_logo=cfg.model.use_logo)
        ak = sys.m3_actor(oh.reshape(B, -1), h_actor, v_cur, xh[:, 155:182], ot, ml, mg, ee_k, et_k, qskip)
        if k == 0:
            a0_out = ak

        smooth = smooth + (ak - ap).pow(2).mean() / float(horizon)
        gk = sys.m3_actor.compute_skip_gate(et_k)
        up_res = up_res + (gk * (ak - gk * qskip).pow(2)).mean() / float(horizon)

        xn, dlog, _ = sys.m4_wm.step(xh, ak, ap, m_k, xi)
        qe = (xn[:, 13:42] - xref[:, 13:42]).pow(2).mean(-1)
        qde = (xn[:, 42:71] - xref[:, 42:71]).pow(2).mean(-1)
        bpe = (xn[:, 71:113] - xref[:, 71:113]).reshape(-1, 14, 3).pow(2).sum(-1).mean(-1)
        ee_n_r = torch.cat([xn[:, 101:104], xn[:, 110:113], xn[:, 80:83], xn[:, 89:92]], -1)
        ee_r_r = torch.cat([xref[:, 101:104], xref[:, 110:113], xref[:, 80:83], xref[:, 89:92]], -1)
        eee = (ee_n_r - ee_r_r).reshape(-1, 4, 3).pow(2).sum(-1).mean(-1)
        rote = (xn[:, 113:125] - xref[:, 113:125]).pow(2).sum(-1)
        rze = (xn[:, 0] - xref[:, 0]).pow(2)
        Rp = rot6d_to_mat(xn[:, 1:7].float())
        uc = Rp[:, 2, 2].clamp(0.0, 1.0)
        hr = (xn[:, 0] / xref[:, 0].clamp_min(0.4)).clamp(0.0, 1.1)
        hg = torch.exp(-12.0 * torch.relu(xref[:, 0] - xn[:, 0]).pow(2))
        ug = (0.10 + 0.90 * uc * hr.clamp(0.0, 1.0)) * hg

        w = c_hat * (gamma ** k) * (1.0 - gamma)
        mb_terms["q"] = mb_terms["q"] + w * ug * 0.26 * torch.exp(-4.0 * qe)
        mb_terms["qd"] = mb_terms["qd"] + w * ug * 0.08 * torch.exp(-0.15 * qde)
        mb_terms["bp"] = mb_terms["bp"] + w * ug * 0.22 * torch.exp(-12.0 * bpe)
        mb_terms["ee"] = mb_terms["ee"] + w * ug * 0.14 * torch.exp(-16.0 * eee)
        mb_terms["rot"] = mb_terms["rot"] + w * ug * 0.16 * torch.exp(-2.0 * rote)
        mb_terms["rz"] = mb_terms["rz"] + w * ug * 0.18 * torch.exp(-10.0 * rze)
        mb_terms["cos"] = mb_terms["cos"] + w * hg * 0.12 * uc
        mb_terms["h"] = mb_terms["h"] + torch.zeros_like(w)
        mb_terms["total"] = mb_terms["total"] + w * sys.m4_wm.differentiable_mb_reward(xn, xref).float()

        zn = sys.m2_task(sys.m4_wm.attach_rho_to_task_187(xn))
        hpn = sys.m5_priv(m_k, xn[:, 7:10].detach(), xi)
        if getattr(tr, "use_plan_c", False) and hasattr(sys.m6_succ, "normalized_potential"):
            with torch.no_grad():
                xgol_nxt = env.bank.build_task_ref_187(snap["clip_id"], snap["clip_frame"] + k + 1 + tr.horizon_end)
                zg_nxt = sys.m2_task(xgol_nxt)
                hp_cur = sys.m5_priv(m_k, xh[:, 7:10].detach(), xi)
                phi_cur = sys.m6_succ.normalized_potential(zc.detach(), hp_cur, zg).float()
            phi_nxt = sys.m6_succ.normalized_potential(zn, hpn, zg_nxt).float()
            c_nxt_tmp = c_hat * (1.0 - torch.sigmoid(dlog).float()).clamp(0.0, 1.0)
            qb = gamma * c_nxt_tmp * phi_nxt - (c_hat * phi_cur).detach()
            j_bfm = j_bfm + ((lam ** k / Z) * qb).mean()
        else:
            qb = (
                tr.logo_local_weight * sys.m6_succ.pessimistic_q(zc, zn, hpn, zl, gamma=gamma)
                + tr.logo_global_weight * sys.m6_succ.pessimistic_q(zc, zn, hpn, zg, gamma=gamma)
            )
            j_bfm = j_bfm + (c_hat * (lam ** k / Z) * qb).mean()

        gb = -Rp[:, 2, :]
        et_k = tilt_angle_from_gravity(gb)
        d_sig = torch.sigmoid(dlog).float()
        if getattr(tr, "use_soft_termination", True):
            with torch.no_grad():
                R_rk = rot6d_to_mat(xref[:, 1:7].float())
                rt_k = torch.acos(R_rk[:, 2, 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))
            p_fh = torch.sigmoid(((xn[:, 0].float() - xref[:, 0].float()).abs() - 0.28) * 30.0)
            p_ft = torch.sigmoid((torch.relu(et_k.float() - rt_k) - 0.85) * 12.0)
            d_eff = torch.clamp(d_sig + (1.0 - d_sig) * torch.maximum(p_fh, p_ft) * use_soft_term, 0.0, 1.0)
        else:
            d_eff = d_sig
        ee_n = ee_n_r
        ee_r = ee_r_r
        ee_k = torch.cat([(ee_r - ee_n).clamp(-2.0, 2.0), snap["e_err"][:, 12:]], -1)
        ot_n = torch.cat([xn[:, 13:42] - default_q, xn[:, 42:71], xn[:, 10:13], gb, ak, ot[:, 93:99]], -1)
        oh = torch.cat([oh[:, 1:, :], ot_n.unsqueeze(1)], dim=1)
        ot = ot_n
        xh = xn
        ap = ak
        c_hat = c_hat * (1.0 - d_eff).clamp(0.0, 1.0)
        v_cur = xn[:, 7:10].detach()
    c_hat_end_mean = float(c_hat.mean().item())

    # Terminal V_H via M10 + saturation audit
    with torch.no_grad():
        xrefH = env.bank.build_task_ref_187(snap["clip_id"], snap["clip_frame"] + horizon + 1)
        xgolH = env.bank.build_task_ref_187(snap["clip_id"], snap["clip_frame"] + horizon + tr.horizon_end)
        zlH = sys.m2_task(xrefH)
        zgH = sys.m2_task(xgolH)
    qskipH = ((xrefH[:, 13:42] - default_q) / ascale).clamp(-6.0, 6.0)
    zH = sys.m2_task(sys.m4_wm.attach_rho_to_task_187(xh))
    mlH, mgH = sys.m2_task.compute_logo_pair(zH.detach(), zlH, zgH, use_logo=cfg.model.use_logo)
    aH = sys.m3_actor(oh.reshape(B, -1), h_actor, v_cur, xh[:, 155:182], ot, mlH, mgH, ee_k, et_k, qskipH)
    hpH = sys.m5_priv(m_k, xh[:, 7:10].detach(), xi)
    vH_raw = sys.m10_q_aux.pessimistic_q(xh, hpH, aH, zgH, v_clip_raw=cfg.optim.v_clip_raw).float()
    lo_m10, hi_m10 = sys.m10_q_aux.clip_range
    vH_pct_hi = float((vH_raw.detach() >= hi_m10 - 1e-3).float().mean().item() * 100.0)
    vH_pct_lo = float((vH_raw.detach() <= lo_m10 + 1e-3).float().mean().item() * 100.0)
    vH_disc = (1.0 - gamma) * c_hat * (gamma ** horizon) * vH_raw.clamp(-5.0, 80.0)

    # k=0 off-policy critics (diagnostic even if w_aux / w_cpr == 0)
    assert a0_out is not None
    q_aux_k0 = sys.m10_q_aux.pessimistic_q(snap["x_wm"], hp0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw)
    q_cpr_k0 = sys.m9_q_cpr.pessimistic_q(snap["x_wm"], hp0, a0_out, z_gol_0, v_clip_raw=cfg.optim.v_clip_raw)
    q_aux_norm = q_aux_k0.mean() / q_aux_k0.abs().detach().mean().clamp_min(1.0)
    q_cpr_norm = q_cpr_k0.mean() / q_cpr_k0.abs().detach().mean().clamp_min(1.0)

    # Effective scaling matching compute_actor_plan_c_env_loss or compute_actor_step0_loss
    if getattr(tr, "use_plan_c", False):
        mb_scale = 1.0 / (1.0 - (gamma ** horizon))
        bfm_scale = getattr(tr, "plan_c_beta_bfm", 1.0)
    else:
        mb_scale = tr.alpha_mb / max(meta["rms_mb"]["std"], 0.25)
        bfm_min_std = getattr(tr, "bfm_rms_min_std", 1.0)
        bfm_scale = tr.alpha_bfm_end / max(meta["rms_bfm"]["std"], bfm_min_std)
    w_sm = getattr(tr, "w_smooth", 0.005)
    w_ur = getattr(tr, "w_upright_res", 0.0)

    params = [p for p in sys.m3_actor.parameters() if p.requires_grad]

    def gvec(scalar: torch.Tensor) -> torch.Tensor:
        if not scalar.requires_grad:
            return torch.zeros(sum(p.numel() for p in params), device=dev)
        gs = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)])

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(((a @ b) / (a.norm() * b.norm() + 1e-12)).item())

    g_mb = gvec(-mb_terms["total"].mean() * mb_scale)
    g_vH = gvec(-vH_disc.mean() * mb_scale)
    g_bfm_raw = gvec(-j_bfm)
    g_bfm_eff = g_bfm_raw * bfm_scale
    g_smooth = gvec(w_sm * smooth) if w_sm > 0 else torch.zeros_like(g_mb)
    g_upres = gvec(w_ur * up_res) if w_ur > 0 else torch.zeros_like(g_mb)
    g_qaux0 = gvec(-tr.w_aux * q_aux_norm) if tr.w_aux > 0 else torch.zeros_like(g_mb)
    g_qcpr0 = gvec(-tr.w_cpr * q_cpr_norm) if tr.w_cpr > 0 else torch.zeros_like(g_mb)

    mb_norm = max(1e-12, float(g_mb.norm().item()))
    terms_out = {}
    for name, val_t, g_t in [
        ("J_mb_16step (effective)", mb_terms["total"].mean(), g_mb),
        ("V_H_at_16 (M10 effective)", vH_disc.mean(), g_vH),
        ("J_bfm (effective)", j_bfm, g_bfm_eff),
        (f"{w_ur} * upright_res_pen", w_ur * up_res, g_upres),
        (f"{w_sm} * smooth_pen", w_sm * smooth, g_smooth),
        ("w_aux * q_aux_k0", tr.w_aux * q_aux_norm, g_qaux0),
        ("w_cpr * q_cpr_k0", tr.w_cpr * q_cpr_norm, g_qcpr0),
    ]:
        gn = float(g_t.norm().item())
        cval = cos(g_t, g_mb) if gn > 1e-12 else 0.0
        terms_out[name] = {
            "val": round(float(val_t.detach().item()), 5),
            "gnorm_eff": gn,
            "ratio_vs_mb": round(gn / mb_norm, 4),
            "cos_with_mb": round(cval, 4),
        }

    # Total opposing projection against J_mb
    opp_proj = 0.0
    for name, entry in terms_out.items():
        if name.startswith("J_mb"):
            continue
        if entry["cos_with_mb"] < 0.0:
            opp_proj += entry["gnorm_eff"] * (-entry["cos_with_mb"])

    sub_out = {}
    for k in ("q", "qd", "bp", "ee", "rot", "rz", "cos", "h"):
        gk_vec = gvec(-mb_terms[k].mean() * mb_scale)
        gn = float(gk_vec.norm().item())
        sub_out[k] = {
            "val": round(float(mb_terms[k].mean().detach().item()), 5),
            "gnorm_eff": round(gn, 5),
            "share_vs_mb_pct": round(100.0 * gn / mb_norm, 1),
            "cos_with_mb": round(cos(gk_vec, g_mb), 4),
        }

    return {
        "horizon": horizon,
        "c_hat_end_mean": round(c_hat_end_mean, 4),
        "effective_scales": {
            "mb_scale (alpha_mb / max(std, 0.25))": round(mb_scale, 3),
            "bfm_scale (alpha_bfm / max(std, 0.05))": round(bfm_scale, 3),
        },
        "vH_saturation": {
            "m10_clip_range": [lo_m10, hi_m10],
            "vH_raw_mean": round(float(vH_raw.detach().mean().item()), 4),
            "pct_at_clip_hi": round(vH_pct_hi, 1),
            "pct_at_clip_lo": round(vH_pct_lo, 1),
        },
        "opposing_grad_cancel_pct_of_mb": round(100.0 * opp_proj / mb_norm, 1),
        "actor_terms": terms_out,
        "rmb_subterms": sub_out,
    }


def detect_red_flags(
    meta: dict[str, Any],
    skills_rep: dict[str, dict[str, float]],
    grad_rep: dict[str, Any],
) -> list[str]:
    flags: list[str] = []
    vh = grad_rep["actor_terms"]["V_H_at_16 (M10 effective)"]
    sat = grad_rep["vH_saturation"]
    if vh["gnorm_eff"] < 1e-4 or sat["pct_at_clip_hi"] > 20.0 or sat["pct_at_clip_lo"] > 20.0:
        flags.append(
            f"[RED FLAG 1: DEAD/SATURATED CRITIC] V_H gnorm={vh['gnorm_eff']:.2e}, "
            f"clip_range={sat['m10_clip_range']}, at_hi={sat['pct_at_clip_hi']}%, at_lo={sat['pct_at_clip_lo']}%"
        )
    if grad_rep["opposing_grad_cancel_pct_of_mb"] > 25.0:
        flags.append(
            f"[RED FLAG 2: GRADIENT CANCELLATION] Opposing terms cancel {grad_rep['opposing_grad_cancel_pct_of_mb']}% of J_mb!"
        )
    for name, entry in grad_rep["actor_terms"].items():
        if not name.startswith("J_mb") and entry["cos_with_mb"] < -0.15 and entry["ratio_vs_mb"] > 0.25:
            flags.append(
                f"[RED FLAG 2b: ANTI-ALIGNED TERM] {name}: ratio_vs_mb={entry['ratio_vs_mb']:.2f}x, cos={entry['cos_with_mb']:.3f}"
            )
    if meta["rms_bfm"]["std"] < 0.025:
        flags.append(
            f"[RED FLAG 3: BFM NOISE AMPLIFICATION] rms_bfm.std={meta['rms_bfm']['std']:.4f} << min_std=0.05"
        )
    if "loco_dance" in skills_rep:
        ld = skills_rep["loco_dance"]
        if ld["height_drop_m"] > 0.15 and ld["tilt_deg"] < 25.0:
            flags.append(
                f"[RED FLAG 4: SQUAT/SIT REWARD HACK] loco_dance height_drop={ld['height_drop_m']:.2f}m "
                f"while tilt={ld['tilt_deg']:.1f}deg, free_bonus_share={ld['free_bonus_share_pct']:.1f}%"
            )
        if abs(ld["wm_minus_env_bias"]) > 0.05:
            flags.append(
                f"[RED FLAG 5: WM-ENV REWARD BIAS] loco_dance wm_minus_env={ld['wm_minus_env_bias']:+.4f}"
            )
    if grad_rep["rmb_subterms"]["rz"]["share_vs_mb_pct"] < 8.0:
        flags.append(
            f"[RED FLAG 4b: WEAK HEIGHT GRADIENT] r_rz grad share is only {grad_rep['rmb_subterms']['rz']['share_vs_mb_pct']}% of J_mb"
        )
    for k, sub in grad_rep["rmb_subterms"].items():
        if sub["cos_with_mb"] < -0.20:
            flags.append(
                f"[RED FLAG 6: SUBTERM CONFLICT] r_{k} conflicts with total J_mb (cos={sub['cos_with_mb']:.3f})"
            )
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, default="ckpt_best.pt")
    parser.add_argument("--skills", type=str, default="loco_dance,flip,climb,carry")
    parser.add_argument("--grad-skill", type=str, default="loco_dance")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollout-steps", type=int, default=150)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--use-m5", action="store_true", help="Use privileged M5 instead of deploy M1")
    parser.add_argument("--raw-weights", action="store_true", help="Use RAW weights instead of EMA")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = BeMimicConfig.load_json(args.run_dir / "config.json")
    cfg.env.num_envs = args.num_envs
    cfg.env.enable_realtime_depth = True
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = args.run_dir / ckpt_path

    bank = G1MotionBank(f"{cfg.data.dataset_root}/manifest.json", split="val", device=args.device)
    env = G1WarpEnv(cfg, bank, device=args.device, eval_mode=True)
    sys, meta = load_system_and_stats(cfg, ckpt_path, args.device, use_ema=not args.raw_weights)
    use_m1 = not args.use_m5
    meta["perception_path"] = "M1_deploy" if use_m1 else "M5_priv"
    meta["split"] = "val"

    skill_list = [s.strip() for s in args.skills.split(",") if s.strip()]
    if args.grad_skill not in skill_list:
        skill_list.insert(0, args.grad_skill)

    skills_rep: dict[str, dict[str, float]] = {}
    grad_snap: dict[str, torch.Tensor] | None = None
    for sk in skill_list:
        rep, snap = analyze_skill_rewards(env, sys, sk, use_m1=use_m1, rollout_steps=args.rollout_steps)
        skills_rep[sk] = rep
        if sk == args.grad_skill:
            grad_snap = snap

    assert grad_snap is not None
    grad_rep = analyze_actor_gradients(cfg, env, sys, grad_snap, meta, use_m1=use_m1, horizon=args.horizon)
    red_flags = detect_red_flags(meta, skills_rep, grad_rep)

    payload = {
        "meta": meta,
        "skills": skills_rep,
        "grad_analysis": grad_rep,
        "red_flags": red_flags,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print("\n=== BeMimic RL Reward & Gradient Analysis ===")
    print(f"Checkpoint: {meta['checkpoint']} | step={meta['step']} | {meta['weight_type']} | {meta['perception_path']} | split=val")
    print(f"RMS stats: rms_mb.std={meta['rms_mb']['std']:.4f}, rms_bfm.std={meta['rms_bfm']['std']:.4f}, M10 clip={meta['m10_clip_range']}")
    print("\n--- Per-Skill Reward Summary ---")
    for sk, r in skills_rep.items():
        print(
            f"  {sk:11s} | r_track={r['r_track']:.3f} r_wm={r['r_mb_wm']:.3f} (bias={r['wm_minus_env_bias']:+.3f}) "
            f"| bonus={r['free_bonus_share_pct']:4.1f}% | pz={r['pelvis_z']:.2f}/{r['ref_z']:.2f}m tilt={r['tilt_deg']:4.1f}deg "
            f"| up_strict={r['upright_strict_pct']:4.1f}% | r_aux={r['r_aux']:.3f}"
        )
    print("\n--- Effective Actor Gradient Budget ---")
    for name, e in grad_rep["actor_terms"].items():
        print(f"  {name:28s} | val={e['val']:+.4f} | gnorm={e['gnorm_eff']:.3e} | vs_mb={e['ratio_vs_mb']:5.2f}x | cos={e['cos_with_mb']:+.3f}")
    print(f"  Opposing gradient cancellation: {grad_rep['opposing_grad_cancel_pct_of_mb']}% of J_mb")
    print("\n--- Red Flags ---")
    if red_flags:
        for f in red_flags:
            print("  " + f)
    else:
        print("  None (all checks healthy!)")
    if args.out is not None:
        print(f"\nSaved JSON: {args.out}")


if __name__ == "__main__":
    main()
