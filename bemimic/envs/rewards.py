"""Model-Based tracking reward (r_MB) and 6-dim AUX hardware safety penalty (r_A).

Aligns with docs/design/index.html:
  - r_MB: short-horizon phase-locked tracking reward + task/climb/carry progress
  - r_A = -0.1*c_rate - 10*c_limit - c_impact - 4*c_slip - c_ankle - 2*c_stumble
"""

from __future__ import annotations

import torch

from bemimic.envs.g1_constants import (
    IDX_L_ANKLE,
    IDX_L_WRIST,
    IDX_PELVIS,
    IDX_R_ANKLE,
    IDX_R_WRIST,
    IDX_TORSO,
)
from bemimic.utils.math3d import so3_log_from_quats


def compute_mb_reward(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    ref_joint_pos: torch.Tensor,
    ref_joint_vel: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    obj_present: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_goal_pos: torch.Tensor,
    l_wrist_pos: torch.Tensor,
    r_wrist_pos: torch.Tensor,
) -> torch.Tensor:
    """Compute bounded per-step Model-Based tracking + interaction reward ``r_MB``."""
    # Joint position & velocity tracking
    q_err = (joint_pos - ref_joint_pos).pow(2).mean(dim=-1)
    qd_err = (joint_vel - ref_joint_vel).pow(2).mean(dim=-1)

    # Local body positions relative to pelvis (14 bodies)
    rel_cur = body_pos_w - body_pos_w[:, IDX_PELVIS : IDX_PELVIS + 1]
    rel_ref = ref_body_pos_w - ref_body_pos_w[:, IDX_PELVIS : IDX_PELVIS + 1]
    body_pos_err = (rel_cur - rel_ref).pow(2).sum(dim=-1).mean(dim=-1)

    # Key end-effector positions (wrists & ankles) and torso/pelvis orientation
    ee_ids = (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)
    ee_err = (rel_cur[:, ee_ids] - rel_ref[:, ee_ids]).pow(2).sum(dim=-1).mean(dim=-1)
    root_z_err = (body_pos_w[:, IDX_PELVIS, 2] - ref_body_pos_w[:, IDX_PELVIS, 2]).pow(2)

    rot_pelvis = so3_log_from_quats(body_quat_w[:, IDX_PELVIS], ref_body_quat_w[:, IDX_PELVIS]).pow(2).sum(dim=-1)
    rot_torso = so3_log_from_quats(body_quat_w[:, IDX_TORSO], ref_body_quat_w[:, IDX_TORSO]).pow(2).sum(dim=-1)

    # Dense upright + steep height-drop shaping: kills crouch/sit reward hacking while preserving stand-up gradients
    from bemimic.utils.math3d import quat_apply_inv
    g_w = torch.tensor([0.0, 0.0, -1.0], device=body_quat_w.device, dtype=body_quat_w.dtype).expand(body_quat_w.shape[0], 3)
    g_b = quat_apply_inv(body_quat_w[:, IDX_PELVIS], g_w)
    upright_cos = (-g_b[:, 2]).clamp(0.0, 1.0)
    cur_z = body_pos_w[:, IDX_PELVIS, 2]
    ref_z = ref_body_pos_w[:, IDX_PELVIS, 2]
    h_ratio = (cur_z / ref_z.clamp_min(0.4)).clamp(0.0, 1.1)
    h_drop = torch.relu(ref_z - cur_z)
    h_gate = torch.exp(-12.0 * h_drop.pow(2))

    upright_gate = (0.10 + 0.90 * upright_cos * h_ratio.clamp(0.0, 1.0)) * h_gate
    r_pose = (
        0.26 * torch.exp(-4.0 * q_err)
        + 0.08 * torch.exp(-0.15 * qd_err)
        + 0.22 * torch.exp(-12.0 * body_pos_err)
        + 0.14 * torch.exp(-16.0 * ee_err)
        + 0.18 * torch.exp(-10.0 * root_z_err)
        + 0.16 * torch.exp(-2.0 * (rot_pelvis + rot_torso))
    )
    r_track = upright_gate * r_pose + h_gate * (0.12 * upright_cos)

    # Carrying bonus when object is active: hand proximity + box-to-goal closeness
    hand_to_obj = 0.5 * (
        torch.linalg.vector_norm(l_wrist_pos - obj_pos, dim=-1)
        + torch.linalg.vector_norm(r_wrist_pos - obj_pos, dim=-1)
    )
    obj_to_goal = torch.linalg.vector_norm(obj_pos[:, :2] - obj_goal_pos[:, :2], dim=-1)
    r_carry = 0.15 * torch.exp(-3.0 * hand_to_obj) + 0.20 * torch.exp(-1.5 * obj_to_goal)
    return r_track + obj_present.float() * r_carry


def compute_aux_safety_reward(
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_lower: torch.Tensor,
    joint_upper: torch.Tensor,
    torso_lin_vel: torch.Tensor,
    body_pos_w: torch.Tensor,
    body_lin_vel_w: torch.Tensor,
    ground_z_feet: torch.Tensor,
    terrain_grad_feet: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """P-BFM / I-BFM 6-dim physical hardware safety penalty (M10 Q_AUX supervision).

    r_A = -0.1*c_rate - 10*c_limit - c_impact - 4*c_slip - c_ankle - 2*c_stumble
    """
    # 1. Action rate / high-frequency motor chatter
    c_rate = (action - prev_action).pow(2).mean(dim=-1)

    # 2. Soft joint limit violation (margin 5% of range)
    span = (joint_upper - joint_lower).clamp_min(0.1)
    lo_vio = torch.relu((joint_lower + 0.05 * span) - joint_pos)
    hi_vio = torch.relu(joint_pos - (joint_upper - 0.05 * span))
    c_limit = (lo_vio + hi_vio).sum(dim=-1)

    # 3. Impact cushioning when torso/pelvis drops near ground at high downward speed
    torso_h = body_pos_w[:, IDX_TORSO, 2]
    down_speed = torch.relu(-torso_lin_vel[:, 2])
    near_ground = (torso_h < 0.55).float()
    c_impact = near_ground * down_speed.pow(2)

    # 4. Foot slippage: horizontal ankle velocity while foot is in true ground contact (< 4 cm)
    l_foot_z = body_pos_w[:, IDX_L_ANKLE, 2] - ground_z_feet[:, 0]
    r_foot_z = body_pos_w[:, IDX_R_ANKLE, 2] - ground_z_feet[:, 1]
    l_contact = (l_foot_z < 0.04).float()
    r_contact = (r_foot_z < 0.04).float()
    l_vxy = torch.linalg.vector_norm(body_lin_vel_w[:, IDX_L_ANKLE, :2], dim=-1)
    r_vxy = torch.linalg.vector_norm(body_lin_vel_w[:, IDX_R_ANKLE, :2], dim=-1)
    c_slip = 0.5 * (l_contact * l_vxy.pow(2) + r_contact * r_vxy.pow(2))

    # 5. Ankle roll overload (joint indices 5 and 11)
    c_ankle = joint_pos[:, 5].pow(2) + joint_pos[:, 11].pow(2)

    # 6. Foot stumble against stair/box edges (high horizontal foot speed at steep terrain edge & low clearance)
    l_low = (l_foot_z < 0.12).float()
    r_low = (r_foot_z < 0.12).float()
    c_stumble = 0.5 * (
        l_low * terrain_grad_feet[:, 0] * l_vxy
        + r_low * terrain_grad_feet[:, 1] * r_vxy
    )

    r_aux = (
        -0.05 * c_rate
        - 2.0 * c_limit
        - 0.5 * c_impact
        - 1.0 * c_slip
        - 0.5 * c_ankle
        - 1.0 * c_stumble
    ).clamp(-10.0, 0.0)

    terms = {
        "c_rate": c_rate,
        "c_limit": c_limit,
        "c_impact": c_impact,
        "c_slip": c_slip,
        "c_ankle": c_ankle,
        "c_stumble": c_stumble,
    }
    return r_aux, terms
