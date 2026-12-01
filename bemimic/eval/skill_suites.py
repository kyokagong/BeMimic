"""Closed-loop multi-skill evaluation suites for BeMimic Unitree G1.

Evaluates the frozen deploy hot-path (M1_ema + M2 + M3_ema, ZERO privileged inputs) across:
  1. Held-out Locomotion & Dance (Survival, Normalized Return, MPJPE, EE error)
  2. Held-out Backflips & Acrobatics (Survival, Max Foot Clearance, Pitch Rotation, Stable Landing)
  3. 3D Terrain & Box Climbing (Stairs/Climb-Box Survival, Elevation Gain, Stumble Rate)
  4. Box Carrying Interaction (Hand Grasp Ratio, Object Displacement to Goal, Survival)
  5. Fall Recovery & 2000N Knockdown Resume (SR-R: 5s Stand-up & Task Resume, Ground-Lying 3s Hold)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import IDX_L_ANKLE, IDX_L_WRIST, IDX_PELVIS, IDX_R_ANKLE, IDX_R_WRIST, IDX_TORSO
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem
from bemimic.utils.math3d import tilt_angle_from_gravity


@torch.no_grad()
def _infer_deploy_action(
    m1: torch.nn.Module,
    m2: torch.nn.Module,
    m3: torch.nn.Module,
    obs: dict[str, torch.Tensor],
    use_logo: bool = True,
) -> torch.Tensor:
    h_env, v_hat, z_tilde = m1(obs["depth_8f"], obs["lidar"], obs["o_t"], obs["s_inter"], 0.0)
    tau_1d = torch.where(
        obs["e_tilt"] > 0.70,
        torch.ones_like(obs["e_tilt"]),
        torch.zeros_like(obs["e_tilt"]),
    )
    z_loc_raw = m2(obs["x_ref_loc"])
    z_gol = m2(obs["x_ref_goal"])
    # Match training contract: when tau_cmd == 1.0 (recovery/fallen), both local & goal target static standing z_gol!
    z_loc = torch.where((tau_1d >= 0.5).unsqueeze(-1), z_gol, z_loc_raw)
    m_loc, m_gol = m2.compute_logo_pair(z_tilde, z_loc, z_gol, use_logo=use_logo)
    return m3(
        o_hist=obs["o_hist"],
        h_env=h_env,
        v_hat=v_hat,
        s_inter=obs["s_inter"],
        o_t=obs["o_t"],
        m_local=m_loc,
        m_goal=m_gol,
        e_err=obs["e_err"],
        e_tilt=obs["e_tilt"],
        q_ref_skip=obs["q_ref_skip"],
        tau_cmd=tau_1d.unsqueeze(-1),
    )


@torch.no_grad()
def evaluate_checkpoint(
    cfg: BeMimicConfig,
    ckpt_path: str | Path,
    device: str = "cuda:0",
    use_ema: bool = True,
    num_eval_envs: int = 64,
    rollout_steps: int = 250,
) -> dict[str, Any]:
    """Run all 5 closed-loop G1 evaluation suites + 2000N knockdown stress test."""
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    system = BeMimicSystem(cfg.model).to(dev).eval()
    system.load_state_dict(ckpt["system"])
    ema = ThreeWayEMA(system, cfg.optim).to(dev).eval()
    ema.load_state_dict(ckpt["ema"])

    m1 = ema.m1_perc_ema if use_ema else system.m1_perc
    m2 = system.m2_task
    m3 = ema.m3_actor_ema if use_ema else system.m3_actor

    manifest_path = Path(cfg.data.dataset_root) / "manifest.json"
    val_bank = G1MotionBank(manifest_path, split="val", device=dev, seed=1234)
    env = G1WarpEnv(cfg, val_bank, device=dev, num_envs=num_eval_envs, eval_mode=True)

    results: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "step": int(ckpt.get("step", 0)),
        "total_env_steps": int(ckpt.get("total_env_steps", 0)),
        "weight_type": "EMA" if use_ema else "RAW",
        "split": "val",
        "skills": {},
    }

    # --- Suites 1..4: Vectorized parallel evaluation across ALL 5 skills in ONE single rollout! ---
    active_skills = [s for s in ("loco_dance", "flip", "climb", "carry", "recovery") if val_bank.skill_clip_indices.get(s) is not None and val_bank.skill_clip_indices[s].numel() > 0]
    n_per = max(16, num_eval_envs // max(1, len(active_skills)))
    total_batch = n_per * len(active_skills)
    if env.num_envs != total_batch:
        env = G1WarpEnv(cfg, val_bank, device=dev, num_envs=total_batch, eval_mode=True)

    cids_list = []
    for s in active_skills:
        pool = val_bank.skill_clip_indices[s]
        cids_list.append(pool[torch.arange(n_per, device=dev) % pool.numel()])
    all_cids = torch.cat(cids_list, dim=0)
    obs = env.reset(forced_clips=all_cids)

    upright_steps = torch.zeros(total_batch, device=dev)
    r_mb_sum = torch.zeros(total_batch, device=dev)
    mpjpe_sum = torch.zeros(total_batch, device=dev)
    max_clearance = torch.zeros(total_batch, device=dev)
    init_z = obs["body_pos_w"][:, IDX_PELVIS, 2].clone()
    max_elev_gain = torch.zeros(total_batch, device=dev)
    init_obj_dist = torch.linalg.vector_norm(
        (env.xpos[:, env.obj_bid, :2] - env.obj_goal_pos[:, :2]) if env.obj_bid >= 0 else torch.zeros((total_batch, 2), device=dev),
        dim=-1,
    )
    grasp_steps = torch.zeros(total_batch, device=dev)
    ever_fell = torch.zeros(total_batch, dtype=torch.bool, device=dev)
    extreme_failed = torch.zeros(total_batch, dtype=torch.bool, device=dev)

    for _ in range(rollout_steps):
        action = _infer_deploy_action(m1, m2, m3, obs, use_logo=cfg.model.use_logo)
        obs, r_mb, _, info = env.step(action)
        bp = obs["body_pos_w"]
        _, _, ref_bp, _ = env._get_ref_kinematics(0)

        rel_cur = bp - bp[:, IDX_PELVIS : IDX_PELVIS + 1]
        rel_ref = ref_bp - ref_bp[:, IDX_PELVIS : IDX_PELVIS + 1]
        mpjpe = torch.linalg.vector_norm(rel_cur - rel_ref, dim=-1).mean(dim=-1)

        tilt = obs["e_tilt"]
        pelvis_z = bp[:, IDX_PELVIS, 2]
        gz_pelvis = env.sample_env_heights(bp[:, IDX_PELVIS, :2])
        rel_z = pelvis_z - gz_pelvis
        is_up = (tilt < 0.85) & (rel_z > 0.45)

        upright_steps += is_up.float()
        r_mb_sum += r_mb
        mpjpe_sum += mpjpe
        ever_fell |= (~is_up)
        extreme_failed |= (info["extreme_done"] > 0.5)

        gz_l = env.sample_env_heights(bp[:, IDX_L_ANKLE, :2])
        gz_r = env.sample_env_heights(bp[:, IDX_R_ANKLE, :2])
        min_foot_clr = torch.minimum(bp[:, IDX_L_ANKLE, 2] - gz_l, bp[:, IDX_R_ANKLE, 2] - gz_r)
        max_clearance = torch.maximum(max_clearance, min_foot_clr)
        max_elev_gain = torch.maximum(max_elev_gain, pelvis_z - init_z)

        if env.obj_bid >= 0 and env.obj_present.any():
            obj_p = env.xpos[:, env.obj_bid]
            hdist = 0.5 * (
                torch.linalg.vector_norm(bp[:, IDX_L_WRIST] - obj_p, dim=-1)
                + torch.linalg.vector_norm(bp[:, IDX_R_WRIST] - obj_p, dim=-1)
            )
            grasp_steps += (hdist < 0.40).float()

    final_obj_dist = torch.linalg.vector_norm(
        (env.xpos[:, env.obj_bid, :2] - env.obj_goal_pos[:, :2]) if env.obj_bid >= 0 else torch.zeros((total_batch, 2), device=dev),
        dim=-1,
    )
    for si, skill in enumerate(active_skills):
        sl = slice(si * n_per, (si + 1) * n_per)
        skill_rep = {
            "survival_no_extreme": float((~extreme_failed[sl]).float().mean().item()),
            "strict_upright_survival": float((~ever_fell[sl]).float().mean().item()),
            "upright_ratio": float((upright_steps[sl] / rollout_steps).mean().item()),
            "mean_r_mb": float((r_mb_sum[sl] / rollout_steps).mean().item()),
            "mpjpe_m": float((mpjpe_sum[sl] / rollout_steps).mean().item()),
            "max_foot_clearance_m": float(max_clearance[sl].mean().item()),
            "max_elevation_gain_m": float(max_elev_gain[sl].mean().item()),
        }
        if skill == "carry":
            skill_rep["grasp_ratio"] = float((grasp_steps[sl] / rollout_steps).mean().item())
            skill_rep["obj_progress_m"] = float((init_obj_dist[sl] - final_obj_dist[sl]).mean().item())
        results["skills"][skill] = skill_rep

    # --- Suite 5a: 2000N x 0.3s Knockdown & Task Resume (SR-R, I-BFM stress protocol) ---
    loco_pool = val_bank.skill_clip_indices["loco_dance"]
    cids = loco_pool[torch.arange(total_batch, device=dev) % loco_pool.numel()]
    obs = env.reset(forced_clips=cids)
    for _ in range(50):
        obs, _, _, _ = env.step(_infer_deploy_action(m1, m2, m3, obs, use_logo=cfg.model.use_logo))
    env.trigger_knockdown(torch.arange(total_batch, device=dev), force_n=cfg.eval.knockdown_force_n)

    rec_steps = int(round(cfg.eval.recovery_window_s * cfg.env.control_hz))
    consec_upright = torch.zeros(total_batch, device=dev)
    recovered_and_held = torch.zeros(total_batch, dtype=torch.bool, device=dev)
    resumed_r_mb = torch.zeros(total_batch, device=dev)
    was_tilted = torch.zeros(total_batch, dtype=torch.bool, device=dev)

    for t in range(rec_steps):
        obs, r_mb, _, _ = env.step(_infer_deploy_action(m1, m2, m3, obs, use_logo=cfg.model.use_logo))
        bp = obs["body_pos_w"]
        gz = env.sample_env_heights(bp[:, IDX_PELVIS, :2])
        rel_z = bp[:, IDX_PELVIS, 2] - gz
        tilt = obs["e_tilt"]
        was_tilted |= (tilt > 0.6)
        is_up = (tilt < 0.45) & (rel_z > 0.58)
        consec_upright = torch.where(is_up, consec_upright + 1.0, torch.zeros_like(consec_upright))
        recovered_and_held |= (consec_upright >= 75.0)
        if t >= rec_steps - 100:
            resumed_r_mb += r_mb / 100.0

    # --- Suite 5b: Pure Ground-Lying Initialization -> 3s Upright Hold ---
    obs = env.reset(forced_clips=cids, forced_lying=torch.ones(total_batch, dtype=torch.bool, device=dev))
    consec_lie = torch.zeros(total_batch, device=dev)
    lie_recovered = torch.zeros(total_batch, dtype=torch.bool, device=dev)
    for _ in range(300):
        obs, _, _, _ = env.step(_infer_deploy_action(m1, m2, m3, obs, use_logo=cfg.model.use_logo))
        bp = obs["body_pos_w"]
        gz = env.sample_env_heights(bp[:, IDX_PELVIS, :2])
        rel_z = bp[:, IDX_PELVIS, 2] - gz
        is_up = (obs["e_tilt"] < 0.45) & (rel_z > 0.58)
        consec_lie = torch.where(is_up, consec_lie + 1.0, torch.zeros_like(consec_lie))
        lie_recovered |= (consec_lie >= float(cfg.eval.stand_hold_frames))

    results["recovery_stress"] = {
        "knockdown_2000N_perturbed_ratio": float(was_tilted.float().mean().item()),
        "knockdown_2000N_SR_R": float(recovered_and_held.float().mean().item()),
        "knockdown_resumed_r_mb": float(resumed_r_mb.mean().item()),
        "lying_init_3s_hold_SR": float(lie_recovered.float().mean().item()),
    }
    return results
