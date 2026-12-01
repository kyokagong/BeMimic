#!/usr/bin/env python3
"""Deep diagnostic for BeMimic v4: Physics breakdown, M4 WM accuracy, coordinate parity, and gradient alignment oracle."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import G1_ACTION_SCALE_DEFAULT, G1_DEFAULT_JOINT_POS
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem
from bemimic.utils.math3d import rot6d_to_mat, tilt_angle_from_gravity


def load_system(cfg: BeMimicConfig, ckpt_path: str, device: str, use_ema: bool = True) -> BeMimicSystem:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sys = BeMimicSystem(cfg.model).to(device).eval()
    sys.load_state_dict(ckpt["system"])
    if use_ema and "ema" in ckpt:
        ema_sd = ckpt["ema"]
        if "actor" in ema_sd:
            sys.m3_actor.load_state_dict(ema_sd["actor"])
        if "perc" in ema_sd:
            sys.m1_perc.load_state_dict(ema_sd["perc"])
        if "succ" in ema_sd:
            sys.m6_succ.load_state_dict(ema_sd["succ"])
        if "q_cpr" in ema_sd:
            sys.m9_q_cpr.load_state_dict(ema_sd["q_cpr"])
        if "q_aux" in ema_sd:
            sys.m10_q_aux.load_state_dict(ema_sd["q_aux"])
    return sys


@torch.no_grad()
def test_coord_and_reward_parity(env: G1WarpEnv, sys: BeMimicSystem) -> dict:
    """Test D: Verify x_wm vs x_ref_loc parity at t=0 (standing reset) and differentiable_mb_reward vs real r_mb."""
    N = env.num_envs
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={"loco_dance": 1.0}, start_at_zero=True)
    obs = env.reset(
        forced_clips=cids,
        forced_frames=fids,
        forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device),
    )
    x_wm = obs["x_wm"]
    x_ref = obs["x_ref_loc"]
    x_task = obs["x_task"]
    out = {
        "t0_root_z_cur": float(x_wm[:, 0].mean()),
        "t0_root_z_ref": float(x_ref[:, 0].mean()),
        "t0_root_z_absdiff": float((x_wm[:, 0] - x_ref[:, 0]).abs().mean()),
        "t0_rot6d_absdiff": float((x_wm[:, 1:7] - x_ref[:, 1:7]).abs().mean()),
        "t0_root_vel_absdiff": float((x_wm[:, 7:13] - x_ref[:, 7:13]).abs().mean()),
        "t0_q_absdiff": float((x_wm[:, 13:42] - x_ref[:, 13:42]).abs().mean()),
        "t0_qd_absdiff": float((x_wm[:, 42:71] - x_ref[:, 42:71]).abs().mean()),
        "t0_bp_absdiff": float((x_wm[:, 71:113] - x_ref[:, 71:113]).abs().mean()),
        "t0_krot_absdiff": float((x_wm[:, 113:149] - x_ref[:, 113:149]).abs().mean()),
        "t0_bp_cur_norm": float(x_wm[:, 71:113].abs().mean()),
        "t0_bp_ref_norm": float(x_ref[:, 71:113].abs().mean()),
        "t0_krot_cur_norm": float(x_wm[:, 113:149].abs().mean()),
        "t0_krot_ref_norm": float(x_ref[:, 113:149].abs().mean()),
        "t0_diff_mb_reward_at_reset": float(sys.m4_wm.differentiable_mb_reward(x_wm, x_ref).mean()),
    }
    # Step 1 step with pure ref and compare real r_mb vs differentiable_mb_reward
    next_obs, r_real, _, info = env.step(obs["q_ref_skip"])
    r_diff = sys.m4_wm.differentiable_mb_reward(info["next_obs_pre_reset"]["x_wm"], obs["x_ref_loc"])
    out["step1_r_real_mean"] = float(r_real.mean())
    out["step1_r_diff_mean"] = float(r_diff.mean())
    out["step1_r_absdiff"] = float((r_real - r_diff).abs().mean())
    out["t0_xtask_vs_xref_max_diff"] = float((x_task[:, :149] - x_ref[:, :149]).abs().max())
    return out


@torch.no_grad()
def test_wm_rollout_accuracy(env: G1WarpEnv, sys: BeMimicSystem, horizon: int = 8) -> dict:
    """Test B: Compare M4 1..8-step open-loop rollout against real MuJoCo-Warp under policy actions."""
    cids, fids = env.bank.sample_clips_and_frames(128, skill_weights={"loco_dance": 0.4, "climb": 0.2, "flip": 0.2, "recovery": 0.2})
    obs = env.reset(
        forced_clips=cids,
        forced_frames=fids,
        forced_lying=torch.zeros(128, dtype=torch.bool, device=env.device),
    )
    # Warmup 5 steps so velocities/contacts are live
    for _ in range(5):
        obs, _, _, _ = env.step(obs["q_ref_skip"])

    x_hat = obs["x_wm"].clone()
    a_prev = env.prev_action.clone()
    m_0 = obs["m_t"].clone()
    xi_0 = obs["xi"].clone()

    per_k = []
    for k in range(1, horizon + 1):
        h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
        z_cur = sys.m2_task(obs["x_task"])
        z_loc = sys.m2_task(obs["x_ref_loc"])
        z_gol = sys.m2_task(obs["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(z_cur, z_loc, z_gol)
        act = sys.m3_actor(obs["o_hist"], h, obs["v_sim"], obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"])

        x_ref_k = obs["x_ref_loc"].clone()
        x_hat, _, _ = sys.m4_wm.step(x_hat, act, a_prev, m_0, xi_0)
        a_prev = act

        obs, r_real, _, info = env.step(act)
        x_real = info["next_obs_pre_reset"]["x_wm"]
        r_pred = sys.m4_wm.differentiable_mb_reward(x_hat, x_ref_k)
        r_true_diff = sys.m4_wm.differentiable_mb_reward(x_real, x_ref_k)

        R_hat = rot6d_to_mat(x_hat[:, 1:7].float())
        R_real = rot6d_to_mat(x_real[:, 1:7].float())
        tilt_hat = tilt_angle_from_gravity(-R_hat[:, 2, :])
        tilt_real = tilt_angle_from_gravity(-R_real[:, 2, :])

        # Correlation between predicted and true r_mb
        rp = r_pred - r_pred.mean()
        rt = r_true_diff - r_true_diff.mean()
        corr = float((rp * rt).sum() / (rp.norm() * rt.norm() + 1e-8))

        per_k.append({
            "k": k,
            "root_z_mae": float((x_hat[:, 0] - x_real[:, 0]).abs().mean()),
            "tilt_mae_rad": float((tilt_hat - tilt_real).abs().mean()),
            "q_mae_rad": float((x_hat[:, 13:42] - x_real[:, 13:42]).abs().mean()),
            "qd_mae": float((x_hat[:, 42:71] - x_real[:, 42:71]).abs().mean()),
            "bp_mae_m": float((x_hat[:, 71:113] - x_real[:, 71:113]).abs().mean()),
            "r_pred_mean": float(r_pred.mean()),
            "r_real_mean": float(r_real.mean()),
            "r_bias": float((r_pred - r_true_diff).mean()),
            "r_corr": corr,
        })
    return {"wm_rollout": per_k}


def test_gradient_oracle(env: G1WarpEnv, sys: BeMimicSystem, cfg: BeMimicConfig) -> dict:
    """Test C: Real-physics finite-difference oracle for ∂J_mb/∂a, ∂J_bfm/∂a, ∂Q_aux/∂a, ∂Q_cpr/∂a."""
    N = 128
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={"loco_dance": 1.0})
    obs0 = env.reset(
        forced_clips=cids,
        forced_frames=fids,
        forced_lying=torch.zeros(N, dtype=torch.bool, device=env.device),
    )
    # Step 15 frames with pure ref so robot is starting to tilt (~0.3s in, critical balance moment!)
    for _ in range(15):
        obs0, _, _, _ = env.step(obs0["q_ref_skip"])

    # Snapshot exact MuJoCo-Warp state for fair finite-difference comparison
    snap_qpos = env.qpos.clone()
    snap_qvel = env.qvel.clone()
    snap_prev = env.prev_action.clone()
    snap_lag = env.lag_buffer.clone()
    snap_frames = env.clip_frames.clone()
    snap_ep = env.ep_step.clone()
    snap_hist = env.proprio_hist.clone()

    def restore():
        env.qpos.copy_(snap_qpos)
        env.qvel.copy_(snap_qvel)
        env.prev_action.copy_(snap_prev)
        env.lag_buffer.copy_(snap_lag)
        env.clip_frames.copy_(snap_frames)
        env.ep_step.copy_(snap_ep)
        env.proprio_hist.copy_(snap_hist)

    def eval_action_in_real_sim(a0: torch.Tensor, steps: int = 8) -> tuple[float, float]:
        restore()
        r_sum = 0.0
        obs = obs0
        for s in range(steps):
            act = a0 if s == 0 else obs["q_ref_skip"]
            obs, r_mb, _, _ = env.step(act)
            r_sum += float(r_mb.mean())
        up = float((obs["e_tilt"] < 0.7).float().mean())
        return r_sum / steps, up

    with torch.no_grad():
        h_priv = sys.m5_priv(obs0["m_t"], obs0["v_sim"], obs0["xi"])
        z_cur = sys.m2_task(obs0["x_task"])
        z_loc = sys.m2_task(obs0["x_ref_loc"])
        z_gol = sys.m2_task(obs0["x_ref_goal"])
        ml, mg = sys.m2_task.compute_logo_pair(z_cur, z_loc, z_gol)
        a_base = sys.m3_actor(obs0["o_hist"], h_priv, obs0["v_sim"], obs0["s_inter"], obs0["o_t"], ml, mg, obs0["e_err"], obs0["e_tilt"], obs0["q_ref_skip"])

    base_r, base_up = eval_action_in_real_sim(a_base, steps=8)

    # Compute gradients of each term wrt a0
    grads = {}
    for name in ("J_mb_1step", "J_mb_8step", "J_bfm_step0", "Q_aux", "Q_cpr"):
        a_var = a_base.detach().clone().requires_grad_(True)
        if name == "J_mb_1step":
            x1, _, _ = sys.m4_wm.step(obs0["x_wm"], a_var, snap_prev, obs0["m_t"], obs0["xi"])
            val = sys.m4_wm.differentiable_mb_reward(x1, obs0["x_ref_loc"]).mean()
        elif name == "J_mb_8step":
            xh = obs0["x_wm"]
            ap = snap_prev
            val = xh.new_tensor(0.0)
            for k in range(8):
                ak = a_var if k == 0 else obs0["q_ref_skip"]
                xh, _, _ = sys.m4_wm.step(xh, ak, ap, obs0["m_t"], obs0["xi"])
                ap = ak
                frac = k / 7.0
                xref = (1.0 - frac) * obs0["x_ref_loc"] + frac * obs0["x_ref_goal"]
                val = val + (0.98 ** k) * sys.m4_wm.differentiable_mb_reward(xh, xref).mean()
        elif name == "J_bfm_step0":
            x1, _, _ = sys.m4_wm.step(obs0["x_wm"], a_var, snap_prev, obs0["m_t"], obs0["xi"])
            z1 = sys.m2_task(sys.m4_wm.attach_rho_to_task_187(x1))
            h1 = sys.m5_priv(obs0["m_t"], x1[:, 7:10].detach(), obs0["xi"])
            val = sys.m6_succ.pessimistic_q(z_cur, z1, h1, z_gol, gamma=0.98).mean()
        elif name == "Q_aux":
            val = sys.m10_q_aux.pessimistic_q(obs0["x_wm"], h_priv, a_var, z_gol, v_clip_raw=True).mean()
        elif name == "Q_cpr":
            val = sys.m9_q_cpr.pessimistic_q(obs0["x_wm"], h_priv, a_var, z_gol, v_clip_raw=True).mean()
        g = torch.autograd.grad(val, a_var)[0].detach()
        gnorm = g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        g_unit = g / gnorm
        r_plus, up_plus = eval_action_in_real_sim((a_base + 0.5 * g_unit).clamp(-6, 6), steps=8)
        r_minus, up_minus = eval_action_in_real_sim((a_base - 0.5 * g_unit).clamp(-6, 6), steps=8)
        grads[name] = {
            "grad_norm": float(g.norm(dim=-1).mean()),
            "delta_r_plus": r_plus - base_r,
            "delta_r_minus": r_minus - base_r,
            "delta_up_plus": up_plus - base_up,
            "delta_up_minus": up_minus - base_up,
            "aligned": (r_plus - r_minus) > 0,
        }
    return {"base_r_8step": base_r, "base_up_8step": base_up, "oracle": grads}


@torch.no_grad()
def test_checkpoint_comparison(cfg: BeMimicConfig, bank: G1MotionBank, ckpts: dict[str, str], device: str) -> dict:
    """Test A: Compare pure_ref vs ckpts on flat ground vs 3D terrain across skills."""
    results = {}
    for terrain_mode, enable_t in (("flat_only", False), ("full_3d_terrain", True)):
        cfg_t = BeMimicConfig.load_json("/data/kk/BeMimic/runs/bemimic_base_2gpu_4096_v4/config.json")
        cfg_t.env.num_envs = 128
        cfg_t.env.enable_realtime_depth = False
        cfg_t.env.enable_terrains = enable_t
        env = G1WarpEnv(cfg_t, bank, device=device, eval_mode=True)
        cids, fids = bank.sample_clips_and_frames(128, skill_weights={"loco_dance": 1.0}, start_at_zero=True)
        mode_res = {}
        for label, cpath in [("pure_ref", None)] + list(ckpts.items()):
            sys = load_system(cfg_t, cpath, device, use_ema=True) if cpath else None
            obs = env.reset(
                forced_clips=cids,
                forced_frames=fids,
                forced_lying=torch.zeros(128, dtype=torch.bool, device=device),
            )
            da_sum, sat_sum, r_sum, up_sum = 0.0, 0.0, 0.0, 0.0
            up_at = {}
            for t in range(1, 201):
                if sys is None:
                    act = obs["q_ref_skip"]
                    da = 0.0
                else:
                    h = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
                    z_cur = sys.m2_task(obs["x_task"])
                    z_loc = sys.m2_task(obs["x_ref_loc"])
                    z_gol = sys.m2_task(obs["x_ref_goal"])
                    ml, mg = sys.m2_task.compute_logo_pair(z_cur, z_loc, z_gol)
                    act = sys.m3_actor(obs["o_hist"], h, obs["v_sim"], obs["s_inter"], obs["o_t"], ml, mg, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"])
                    da = float((act - obs["q_ref_skip"]).abs().mean())
                obs, r_mb, _, _ = env.step(act)
                up = float((obs["e_tilt"] < 0.7).float().mean())
                da_sum += da
                sat_sum += float((act.abs() > 5.5).float().mean())
                r_sum += float(r_mb.mean())
                up_sum += up
                if t in (25, 50, 100, 200):
                    up_at[f"up_t{t}"] = up
            mode_res[label] = {
                "mean_r_mb": r_sum / 200.0,
                "mean_upright": up_sum / 200.0,
                "mean_abs_delta_a": da_sum / 200.0,
                "action_sat_ratio": sat_sum / 200.0,
                **up_at,
            }
        results[terrain_mode] = mode_res
    return results


def main() -> None:
    device = "cuda:0"
    run_dir = Path("/data/kk/BeMimic/runs/bemimic_base_2gpu_4096_v4")
    cfg = BeMimicConfig.load_json(run_dir / "config.json")
    cfg.env.num_envs = 128
    cfg.env.enable_realtime_depth = False
    bank = G1MotionBank(f"{cfg.data.dataset_root}/manifest.json", split="val", device=device)
    env = G1WarpEnv(cfg, bank, device=device, eval_mode=True)

    sys_600 = load_system(cfg, str(run_dir / "ckpt_000600.pt"), device, use_ema=True)
    sys_fin = load_system(cfg, str(run_dir / "ckpt_final.pt"), device, use_ema=True)

    report = {
        "test_d_coord_parity": test_coord_and_reward_parity(env, sys_fin),
        "test_b_wm_ckpt600": test_wm_rollout_accuracy(env, sys_600, horizon=8),
        "test_b_wm_final": test_wm_rollout_accuracy(env, sys_fin, horizon=8),
        "test_c_grad_oracle_ckpt600": test_gradient_oracle(env, sys_600, cfg),
        "test_c_grad_oracle_final": test_gradient_oracle(env, sys_fin, cfg),
        "test_a_flat_vs_3d": test_checkpoint_comparison(
            cfg,
            bank,
            {
                "v4_ckpt600": str(run_dir / "ckpt_000600.pt"),
                "v4_ckpt1200": str(run_dir / "ckpt_001200.pt"),
                "v4_final": str(run_dir / "ckpt_final.pt"),
            },
            device,
        ),
    }
    out_path = run_dir / "evaluation" / "deep_diagnostic_v4.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
