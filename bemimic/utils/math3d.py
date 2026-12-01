"""3D rigid-body math, Riemannian LOGO spherical log-map, and Unitree G1 left-right symmetry.

All quaternions strictly follow MuJoCo ``wxyz`` convention: ``(..., 4)``.
"""

from __future__ import annotations

import torch


# Unitree G1 29-DoF native joint order:
# 0..5:   L leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
# 6..11:  R leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
# 12..14: waist [yaw, roll, pitch]
# 15..21: L arm [sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw]
# 22..28: R arm [sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw]
G1_MIRROR_JOINT_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,      # L leg <- R leg
    0, 1, 2, 3, 4, 5,        # R leg <- L leg
    12, 13, 14,              # waist stays in place
    22, 23, 24, 25, 26, 27, 28,  # L arm <- R arm
    15, 16, 17, 18, 19, 20, 21,  # R arm <- L arm
)

# Reflection across sagittal XZ plane flips roll and yaw signs, preserves pitch.
G1_MIRROR_JOINT_SIGN: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,           # L leg
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,           # R leg
    -1.0, -1.0, 1.0,                           # waist [yaw, roll, pitch]
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,     # L arm
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,     # R arm
)


def quat_normalize(q: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(eps)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` by unit quaternion ``q`` (wxyz)."""
    q = quat_normalize(q)
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_conj(q), v)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """First two columns of rotation matrix flattened to 6D continuous representation."""
    m = quat_to_mat(q)
    return torch.cat([m[..., :, 0], m[..., :, 1]], dim=-1)


def rot6d_to_mat(rot6d: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    c0 = rot6d[..., :3]
    c1 = rot6d[..., 3:6]
    e0 = c0 / torch.linalg.vector_norm(c0, dim=-1, keepdim=True).clamp_min(eps)
    proj = (e0 * c1).sum(dim=-1, keepdim=True) * e0
    u1 = c1 - proj
    e1 = u1 / torch.linalg.vector_norm(u1, dim=-1, keepdim=True).clamp_min(eps)
    e2 = torch.cross(e0, e1, dim=-1)
    return torch.stack([e0, e1, e2], dim=-1)


def heading_yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract horizontal yaw angle (rad) of local +X axis projected onto XY plane."""
    fwd = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3))
    return torch.atan2(fwd[..., 1], fwd[..., 0])


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def so3_log_from_quats(q_cur: torch.Tensor, q_ref: torch.Tensor, eps: float = 1.0e-7) -> torch.Tensor:
    """Rotation error vector in so(3) mapping ``q_cur`` to ``q_ref``: ``log(q_cur^{-1} * q_ref)``."""
    dq = quat_normalize(quat_mul(quat_conj(q_cur), q_ref))
    # Canonicalize shortest path (w >= 0)
    sign = torch.where(dq[..., :1] < 0.0, -1.0, 1.0)
    dq = dq * sign
    w = dq[..., :1].clamp(-1.0 + eps, 1.0 - eps)
    v = dq[..., 1:]
    v_norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(v_norm, w)
    scale = torch.where(v_norm > 1.0e-5, angle / v_norm.clamp_min(eps), 2.0 / w.clamp_min(eps))
    return v * scale


def tilt_angle_from_gravity(g_body: torch.Tensor, eps: float = 1.0e-7) -> torch.Tensor:
    """Angle (rad) between projected body gravity ``g_body`` and upright ``[0, 0, -1]``."""
    g_unit = g_body / torch.linalg.vector_norm(g_body, dim=-1, keepdim=True).clamp_min(eps)
    cos_tilt = (-g_unit[..., 2]).clamp(-1.0 + eps, 1.0 - eps)
    return torch.acos(cos_tilt)


def spherical_log_map(
    z_anchor: torch.Tensor,
    z_target: torch.Tensor,
    radius: float = 16.0,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """I-BFM LOGO Riemannian logarithmic map on sphere S^{d-1}(radius).

    Computes ``Log_{z_anchor}(z_target) = r * theta * v / ||v||`` in the tangent space
    ``T_{z_anchor} S^{d-1}(r)``, numerically smooth near both ``theta -> 0`` and ``theta -> pi``.
    """
    r_sq = radius * radius
    u_a = z_anchor / torch.linalg.vector_norm(z_anchor, dim=-1, keepdim=True).clamp_min(eps)
    u_t = z_target / torch.linalg.vector_norm(z_target, dim=-1, keepdim=True).clamp_min(eps)
    cos_theta = (u_a * u_t).sum(dim=-1, keepdim=True).clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
    tangent = (u_t - cos_theta * u_a) * radius
    tan_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    # Use atan2(sin, cos) for smooth gradient at theta -> 0
    sin_theta = (tan_norm / radius).clamp(0.0, 1.0)
    theta = torch.atan2(sin_theta, cos_theta)
    # Scale factor: when theta -> 0, (r * theta) / tan_norm -> 1.0
    scale = torch.where(tan_norm > 1.0e-5, (radius * theta) / tan_norm.clamp_min(eps), torch.ones_like(tan_norm))
    _ = r_sq
    return tangent * scale


def mirror_g1_joints(q: torch.Tensor) -> torch.Tensor:
    """Mirror 29-DoF G1 joint positions/velocities/actions across sagittal plane."""
    perm = torch.tensor(G1_MIRROR_JOINT_PERM, device=q.device, dtype=torch.long)
    sign = torch.tensor(G1_MIRROR_JOINT_SIGN, device=q.device, dtype=q.dtype)
    return q.index_select(-1, perm) * sign
