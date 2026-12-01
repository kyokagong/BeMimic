#!/usr/bin/env python3
"""Deep diagnostic for BeMimic v5: M5-vs-M1 perception gap, flat-vs-3D timeline, carry spawn check, M4 1..16 accuracy, and gradient oracle."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import G1_ACTION_SCALE_DEFAULT, G1_DEFAULT_JOINT_POS, IDX_PELVIS
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem
from bemimic.utils.math3d import rot6d_to_mat, tilt_angle_from_gravity


def load_system(cfg: BeMimicConfig, ckpt_path: str, device: str, use_ema: bool = True) -> BeMimicSystem:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sys = BeMimicSystem(cfg.model).to(device).eval()
    sys.load_state_dict(ckpt["system"])
    if use_ema and "ema" in ckpt:
        ema = ThreeWayEMA(sys, cfg.optim).to(device).eval()
        ema.load_state_dict(ckpt["ema"])
        sys.m3_actor.load_state_dict(ema.m3_actor_ema.state_dict())
        sys.m1_perc.load_state_dict(ema.m1_perc_ema.state_dict())
        sys.m6_succ.load_state_dict(ema.m6_succ_ema.state_dict())
        sys.m9_q_cpr.load_state_dict(ema.m9_q_cpr_ema.state_dict())
        sys.m10_q_aux.load_state_dict(ema.m10_q_aux_ema.state_dict())
    return sys


@torch.no_grad()
def eval_policy_slice(env: G1WarpEnv, sys: BeMimicSystem, cids: torch.Tensor, fids: torch.Tensor, use_m1: bool, steps: int = 200) -> dict:
    N = env.num_envs
    obs = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device))
    r_sum, up_sum, da_sum = 0.0, 0.0, 0.0
    ever_fell = torch.zeros(N, dtype=torch.bool, device=env.device)
    up_at = {}
    for t in range(1, steps + 1):
        if use_m1:
            h, v, zc = sys.m1_perc(obs["depth_8f"], obs["lidar"], obs["o_t"], obs["s_inter"], 0.0)
        else:
            h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
            v = obs["v_sim"]
            zc = sys.m2_task(obs["x_task"])
        zl = sys.m2_task(obs["x_ref_loc"])
        zg = sys.m2_task(obs["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(zc, zl, zg, use_logo=sys.cfg.use_logo)
        act = sys.m3_actor(obs["o_hist"], h, v, obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"])
        da_sum += float((act - obs["q_ref_skip"]).abs().mean())
        obs, r_mb, _, _ = env.step(act)
        up_mask = obs["e_tilt"] < 0.7
        ever_fell |= ~up_mask
        r_sum += float(r_mb.mean())
        up_sum += float(up_mask.float().mean())
        if t in (25, 50, 100, 150, 200):
            up_at[f"up_t{t}"] = float(up_mask.float().mean())
    return {
        "mean_r_mb": r_sum / steps,
        "mean_upright": up_sum / steps,
        "strict_4s_survival": float((~ever_fell).float().mean()),
        "mean_abs_delta_a": da_sum / steps,
        **up_at,
    }


@torch.no_grad()
def test_carry_physics(env: G1WarpEnv, sys: BeMimicSystem) -> dict:
    """Inspect why carry falls so fast (t=0..50): check box overlap, pelvis_z, tilt, q_ref vs q."""
    N = env.num_envs
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={"carry": 1.0}, start_at_zero=True)
    obs = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device))
    # Compare pure_ref vs v5 on carry, and also check box distance at t=0
    pel_p0 = obs["body_pos_w"][:, IDX_PELVIS]
    obj_p0 = env.xpos[:, env.obj_bid]
    dist_pel_obj = torch.linalg.vector_norm(pel_p0 - obj_p0, dim=-1)
    qvel_after_1 = []
    trace = []
    for t in range(51):
        h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
        zc = sys.m2_task(obs["x_task"])
        zl = sys.m2_task(obs["x_ref_loc"])
        zg = sys.m2_task(obs["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(zc, zl, zg)
        act = sys.m3_actor(obs["o_hist"], h, obs["v_sim"], obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"])
        obs, r_mb, _, info = env.step(act)
        if t in (0, 2, 5, 10, 20, 35, 50):
            trace.append({
                "t": t,
                "r_mb": float(r_mb.mean()),
                "upright": float((obs["e_tilt"] < 0.7).float().mean()),
                "pelvis_z": float(obs["body_pos_w"][:, IDX_PELVIS, 2].mean()),
                "ref_pz": float(obs["x_ref_loc"][:, 0].mean()),
                "obj_z": float(env.xpos[:, env.obj_bid, 2].mean()),
                "max_qvel": float(env.qvel[:, :6].abs().max(dim=-1).values.mean()),
                "obj_vel": float(env.qvel[:, env.obj_qvel_adr : env.obj_qvel_adr + 3].norm(dim=-1).mean()),
                "r_aux": float(info["r_aux"].mean()),
            })
    return {
        "t0_pelvis_to_obj_dist_m": float(dist_pel_obj.mean()),
        "t0_pelvis_to_obj_min_m": float(dist_pel_obj.min()),
        "t0_obj_present_ratio": float(env.obj_present.float().mean()),
        "t0_ref_root_z_mean": float(obs["x_ref_loc"][:, 0].mean()),
        "trace": trace,
    }


@torch.no_grad()
def test_wm_16step(env: G1WarpEnv, sys: BeMimicSystem) -> list[dict]:
    N = env.num_envs
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={"loco_dance": 0.4, "climb": 0.2, "flip": 0.2, "recovery": 0.2})
    obs = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device))
    for _ in range(5):
        obs, _, _, _ = env.step(obs["q_ref_skip"])

    x_hat = obs["x_wm"].clone()
    a_prev = env.prev_action.clone()
    m_0, xi_0 = obs["m_t"].clone(), obs["xi"].clone()
    out = []
    for k in range(1, 17):
        h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
        zc, zl, zg = sys.m2_task(obs["x_task"]), sys.m2_task(obs["x_ref_loc"]), sys.m2_task(obs["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(zc, zl, zg)
        act = sys.m3_actor(obs["o_hist"], h, obs["v_sim"], obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"])
        xref = obs["x_ref_loc"].clone()
        x_hat, _, _ = sys.m4_wm.step(x_hat, act, a_prev, m_0, xi_0)
        a_prev = act
        obs, r_real, _, info = env.step(act)
        x_real = info["next_obs_pre_reset"]["x_wm"]
        r_pred = sys.m4_wm.differentiable_mb_reward(x_hat, xref)
        r_true = sys.m4_wm.differentiable_mb_reward(x_real, xref)
        rp, rt = r_pred - r_pred.mean(), r_true - r_true.mean()
        corr = float((rp * rt).sum() / (rp.norm() * rt.norm() + 1e-8))
        if k in (1, 4, 8, 12, 16):
            out.append({
                "k": k,
                "root_z_mae": float((x_hat[:, 0] - x_real[:, 0]).abs().mean()),
                "q_mae_rad": float((x_hat[:, 13:42] - x_real[:, 13:42]).abs().mean()),
                "bp_mae_m": float((x_hat[:, 71:113] - x_real[:, 71:113]).abs().mean()),
                "r_pred": float(r_pred.mean()),
                "r_real": float(r_real.mean()),
                "r_bias": float((r_pred - r_true).mean()),
                "r_corr": corr,
            })
    return out


def test_grad_oracle_v5(env: G1WarpEnv, sys: BeMimicSystem) -> dict:
    N = env.num_envs
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={"loco_dance": 1.0})
    obs0 = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device))
    for _ in range(15):
        obs0, _, _, _ = env.step(obs0["q_ref_skip"])

    snap = (env.qpos.clone(), env.qvel.clone(), env.prev_action.clone(), env.lag_buffer.clone(), env.clip_frames.clone(), env.ep_step.clone(), env.proprio_hist.clone())

    def eval_a(a0: torch.Tensor, steps: int = 16) -> float:
        env.qpos.copy_(snap[0]); env.qvel.copy_(snap[1]); env.prev_action.copy_(snap[2])
        env.lag_buffer.copy_(snap[3]); env.clip_frames.copy_(snap[4]); env.ep_step.copy_(snap[5]); env.proprio_hist.copy_(snap[6])
        obs = obs0
        tot = 0.0
        for s in range(steps):
            act = a0 if s == 0 else obs["q_ref_skip"]
            obs, r_mb, _, _ = env.step(act)
            tot += float(r_mb.mean())
        return tot / steps

    with torch.no_grad():
        hp = sys.m5_priv(obs0["m_t"], obs0["v_sim"], obs0["xi"])
        zc, zl, zg = sys.m2_task(obs0["x_task"]), sys.m2_task(obs0["x_ref_loc"]), sys.m2_task(obs0["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(zc, zl, zg)
        a_base = sys.m3_actor(obs0["o_hist"], hp, obs0["v_sim"], obs0["s_inter"], obs0["o_t"], ml, mg, obs0["e_err"], obs0["e_tilt"], obs0["q_ref_skip"])

    base_r = eval_a(a_base, steps=16)
    res = {}
    for name in ("J_mb_16step", "V_H_at_16", "J_bfm_step0", "Q_aux_k0"):
        av = a_base.detach().clone().requires_grad_(True)
        if name in ("J_mb_16step", "V_H_at_16"):
            xh, ap = obs0["x_wm"], snap[2]
            mb_ret = xh.new_tensor(0.0)
            for k in range(16):
                ak = av if k == 0 else obs0["q_ref_skip"]
                xh, _, _ = sys.m4_wm.step(xh, ak, ap, obs0["m_t"], obs0["xi"])
                ap = ak
                xref = env.bank.build_task_ref_187(obs0["clip_id"], obs0["clip_frame"] + k + 1)
                mb_ret = mb_ret + (0.98 ** k) * sys.m4_wm.differentiable_mb_reward(xh, xref).mean()
            if name == "J_mb_16step":
                val = mb_ret
            else:
                hpH = sys.m5_priv(obs0["m_t"], xh[:, 7:10].detach(), obs0["xi"])
                val = sys.m10_q_aux.pessimistic_q(xh, hpH, obs0["q_ref_skip"], zg, v_clip_raw=True).mean()
        elif name == "J_bfm_step0":
            x1, _, _ = sys.m4_wm.step(obs0["x_wm"], av, snap[2], obs0["m_t"], obs0["xi"])
            z1 = sys.m2_task(sys.m4_wm.attach_rho_to_task_187(x1))
            h1 = sys.m5_priv(obs0["m_t"], x1[:, 7:10].detach(), obs0["xi"])
            val = sys.m6_succ.pessimistic_q(zc, z1, h1, zg, gamma=0.98).mean()
        else:
            val = sys.m10_q_aux.pessimistic_q(obs0["x_wm"], hp, av, zg, v_clip_raw=True).mean()
        g = torch.autograd.grad(val, av)[0].detach()
        gu = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        rp = eval_a((a_base + 0.5 * gu).clamp(-6, 6), steps=16)
        rm = eval_a((a_base - 0.5 * gu).clamp(-6, 6), steps=16)
        res[name] = {
            "grad_norm": float(g.norm(dim=-1).mean()),
            "delta_r_plus": rp - base_r,
            "delta_r_minus": rm - base_r,
            "aligned": (rp - rm) > 0,
        }
    return {"base_r_16step": base_r, "oracle": res}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("/data/kk/BeMimic/runs/bemimic_base_2gpu_8196_v5"))
    parser.add_argument("--ckpt-a", type=str, default="ckpt_005004.pt")
    parser.add_argument("--ckpt-b", type=str, default="ckpt_final.pt")
    parser.add_argument("--out", type=str, default="deep_diagnostic_v5.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = args.device
    run_dir = args.run_dir
    cfg = BeMimicConfig.load_json(run_dir / "config.json")
    cfg.env.num_envs = 128
    cfg.env.enable_realtime_depth = True
    bank = G1MotionBank(f"{cfg.data.dataset_root}/manifest.json", split="val", device=device)
    env_3d = G1WarpEnv(cfg, bank, device=device, eval_mode=True)

    tag_a = Path(args.ckpt_a).stem
    tag_b = Path(args.ckpt_b).stem
    sys_a = load_system(cfg, str(run_dir / args.ckpt_a), device, use_ema=True)
    sys_b = load_system(cfg, str(run_dir / args.ckpt_b), device, use_ema=True)

    # 1. Privileged (M5) vs Deploy (M1) gap across skills on 3D terrain
    gap = {}
    for sk in ("loco_dance", "flip", "climb", "carry", "recovery"):
        cids, fids = bank.sample_clips_and_frames(128, skill_weights={sk: 1.0}, start_at_zero=True)
        gap[sk] = {
            f"{tag_a}_M5_priv": eval_policy_slice(env_3d, sys_a, cids, fids, use_m1=False),
            f"{tag_a}_M1_deploy": eval_policy_slice(env_3d, sys_a, cids, fids, use_m1=True),
            f"{tag_b}_M5_priv": eval_policy_slice(env_3d, sys_b, cids, fids, use_m1=False),
            f"{tag_b}_M1_deploy": eval_policy_slice(env_3d, sys_b, cids, fids, use_m1=True),
        }

    # 2. Flat ground check for loco_dance
    cfg_flat = BeMimicConfig.load_json(run_dir / "config.json")
    cfg_flat.env.num_envs = 128
    cfg_flat.env.enable_realtime_depth = True
    cfg_flat.env.enable_terrains = False
    env_flat = G1WarpEnv(cfg_flat, bank, device=device, eval_mode=True)
    cids_l, fids_l = bank.sample_clips_and_frames(128, skill_weights={"loco_dance": 1.0}, start_at_zero=True)
    flat_check = {
        f"{tag_a}_flat_M5": eval_policy_slice(env_flat, sys_a, cids_l, fids_l, use_m1=False),
        f"{tag_a}_flat_M1": eval_policy_slice(env_flat, sys_a, cids_l, fids_l, use_m1=True),
        f"{tag_b}_flat_M5": eval_policy_slice(env_flat, sys_b, cids_l, fids_l, use_m1=False),
        f"{tag_b}_flat_M1": eval_policy_slice(env_flat, sys_b, cids_l, fids_l, use_m1=True),
    }

    report = {
        "perception_gap_3d": gap,
        "flat_check_loco": flat_check,
        "carry_physics": test_carry_physics(env_3d, sys_b),
        "wm_16step": test_wm_16step(env_3d, sys_b),
        "grad_oracle": test_grad_oracle_v5(env_3d, sys_b),
    }
    out_p = run_dir / "evaluation" / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
