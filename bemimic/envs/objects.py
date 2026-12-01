"""Rigid carryable box manager and 27D I-BFM coupled interaction slot ``s^inter``.

``s^inter (27D) = [s^obj (19D), s^con (8D)]`` in pelvis heading-aligned local frame:
  - s^obj (19D):
      rel_pos (3) + rot6d (6) + lin_vel (3) + ang_vel (3) + goal_disp (3) + obj_present (1)
  - s^con (8D):
      left_hand_contact (1) + right_hand_contact (1) + l_wrist_to_obj (3) + r_wrist_to_obj (3)

Strictly zero-padded for non-carrying episodes (obj_present == 0).
"""

from __future__ import annotations

import mujoco
import torch

from bemimic.utils.math3d import quat_apply_inv, quat_conj, quat_from_yaw, quat_mul, quat_to_rot6d


OBJECT_BODY_NAME = "carry_box"
OBJECT_GEOM_NAME = "carry_box_geom"
OBJECT_JOINT_NAME = "carry_box_freejoint"


def add_carry_box_to_spec(
    mj_spec: mujoco.MjSpec,
    half_extent: float = 0.14,
    mass_kg: float = 3.0,
) -> None:
    """Add a single rigid free-floating carryable box body to the MuJoCo MjSpec."""
    body = mj_spec.worldbody.add_body()
    body.name = OBJECT_BODY_NAME
    body.pos = [0.0, 0.0, -10.0]  # Parked below arena when inactive

    jnt = body.add_freejoint()
    jnt.name = OBJECT_JOINT_NAME

    geom = body.add_geom()
    geom.name = OBJECT_GEOM_NAME
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [half_extent, half_extent, half_extent]
    geom.mass = mass_kg
    geom.group = 5  # Visible to depth raycaster
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = [0.75, 0.005, 0.0001]
    geom.rgba = [0.85, 0.45, 0.15, 1.0]


def compute_s_inter_27(
    root_pos: torch.Tensor,
    root_yaw: torch.Tensor,
    l_wrist_pos: torch.Tensor,
    r_wrist_pos: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_quat_wxyz: torch.Tensor,
    obj_lin_vel: torch.Tensor,
    obj_ang_vel: torch.Tensor,
    obj_goal_pos: torch.Tensor,
    obj_present: torch.Tensor,
    box_half_size: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 27D ``s^inter`` strictly zeroed whenever ``obj_present == 0``."""
    q_yaw = quat_from_yaw(root_yaw)
    rel_pos = quat_apply_inv(q_yaw, obj_pos - root_pos)
    q_obj_loc = quat_mul(quat_conj(q_yaw), obj_quat_wxyz)
    rot6d = quat_to_rot6d(q_obj_loc)
    lin_loc = quat_apply_inv(q_yaw, obj_lin_vel)
    ang_loc = quat_apply_inv(q_yaw, obj_ang_vel)
    goal_disp = quat_apply_inv(q_yaw, obj_goal_pos - obj_pos)
    pres = obj_present.float().unsqueeze(-1)  # [N, 1]

    s_obj = torch.cat([rel_pos, rot6d, lin_loc, ang_loc, goal_disp, pres], dim=-1)  # 19D

    lw_vec = quat_apply_inv(q_yaw, obj_pos - l_wrist_pos)
    rw_vec = quat_apply_inv(q_yaw, obj_pos - r_wrist_pos)
    # Contact proximity indicator within box half-size + palm tolerance (0.12m)
    thresh = box_half_size.unsqueeze(-1) + 0.12
    l_con = (torch.linalg.vector_norm(lw_vec, dim=-1, keepdim=True) < thresh).float()
    r_con = (torch.linalg.vector_norm(rw_vec, dim=-1, keepdim=True) < thresh).float()
    s_con = torch.cat([l_con, r_con, lw_vec, rw_vec], dim=-1)  # 8D

    return torch.cat([s_obj, s_con], dim=-1) * pres  # 27D
