"""Pure real-mocap converters for Unitree G1 (29-DoF) 50 Hz canonical NPZ format.

Zero synthetic motion generation: strictly converts real human/robot motion capture
(MotionDecode 120 Hz CSV, OmniRetarget_Dataset G1 NPZ with real paired 7D object poses,
LAFAN1, Bones-SEED) via exact MuJoCo FK.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from bemimic.envs.g1_constants import (
    G1_JOINT_NAMES,
    G1_ROOT_BODY,
    G1_TRACKED_BODY_NAMES,
)


def _quat_slerp_seq(quats: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Hemisphere-consistent linear+renormalized quaternion interpolation (nlerp) in wxyz."""
    q = quats.astype(np.float64).copy()
    # Ensure continuous sign along sequence
    for i in range(1, len(q)):
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] = -q[i]
    out = np.zeros((len(t_dst), 4), dtype=np.float32)
    for c in range(4):
        out[:, c] = np.interp(t_dst, t_src, q[:, c]).astype(np.float32)
    out /= np.linalg.norm(out, axis=-1, keepdims=True).clip(1.0e-8)
    return out


def compute_g1_fk_npz(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    fps: int = 50,
    extra: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Run exact MuJoCo FK on Unitree G1 29-DoF to populate 14 tracked bodies and velocities."""
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg

    spec = get_g1_robot_cfg().spec_fn()
    model = spec.compile()
    data = mujoco.MjData(model)

    j_qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES]
    b_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in G1_TRACKED_BODY_NAMES]

    T = joint_pos.shape[0]
    body_pos_w = np.zeros((T, len(b_ids), 3), dtype=np.float32)
    body_quat_w = np.zeros((T, len(b_ids), 4), dtype=np.float32)

    for t in range(T):
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = root_quat_wxyz[t]
        for j, addr in enumerate(j_qpos_idx):
            data.qpos[addr] = joint_pos[t, j]
        mujoco.mj_kinematics(model, data)
        body_pos_w[t] = data.xpos[b_ids]
        body_quat_w[t] = data.xquat[b_ids]

    dt = 1.0 / float(fps)
    joint_vel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0).astype(np.float32)

    body_ang_vel_w = np.zeros_like(body_lin_vel_w)
    if T > 1:
        q0 = body_quat_w[:-1]
        q1 = body_quat_w[1:]
        dots = (q0 * q1).sum(axis=-1, keepdims=True)
        q1 = np.where(dots < 0.0, -q1, q1)
        w0, x0, y0, z0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        dq_x = -w1 * x0 + x1 * w0 - y1 * z0 + z1 * y0
        dq_y = -w1 * y0 + x1 * z0 + y1 * w0 - z1 * x0
        dq_z = -w1 * z0 - x1 * y0 + y1 * x0 + z1 * w0
        ang = 2.0 * np.stack([dq_x, dq_y, dq_z], axis=-1) / dt
        body_ang_vel_w[:-1] = ang
        body_ang_vel_w[-1] = ang[-1]

    out: dict[str, np.ndarray] = {
        "fps": np.array(fps, dtype=np.int64),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
        "body_lin_vel_w": body_lin_vel_w,
        "body_ang_vel_w": body_ang_vel_w,
        "body_names": np.asarray(G1_TRACKED_BODY_NAMES),
        "joint_names": np.asarray(G1_JOINT_NAMES),
        "robot": np.asarray("g1"),
        "root_body": np.asarray(G1_ROOT_BODY),
    }
    if extra:
        out.update(extra)
    return out


def convert_g1_csv_to_npz(
    csv_path: str | Path,
    src_fps: float = 120.0,
    dst_fps: int = 50,
    max_frames: int = 1200,
) -> dict[str, np.ndarray]:
    """Convert real 36-col Unitree G1 CSV (MotionDecode 120 Hz) to canonical 50 Hz NPZ."""
    path = Path(csv_path)
    with open(path, "r") as f:
        first_line = f.readline().strip()
    skip = 1 if any(ch.isalpha() for ch in first_line) else 0
    arr = np.loadtxt(path, delimiter=",", skiprows=skip, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 36:
        raise ValueError(f"Expected >=36 columns in {path}, got {arr.shape[1]}")
    arr = arr[:, :36]

    root_pos = arr[:, 0:3].copy()
    if skip == 1 and "root_rot_w" in first_line:
        cols = [c.strip() for c in first_line.split(",")]
        w_idx = cols.index("root_rot_w")
        root_quat = arr[:, 3:7].copy() if w_idx == 3 else arr[:, [6, 3, 4, 5]].copy()
    else:
        q_raw = arr[:, 3:7]
        root_quat = q_raw[:, [3, 0, 1, 2]].copy() if abs(q_raw[0, 3]) > abs(q_raw[0, 0]) else q_raw.copy()
    root_quat /= np.linalg.norm(root_quat, axis=-1, keepdims=True).clip(1.0e-8)
    joint_pos = arr[:, 7:36].copy()

    if abs(src_fps - dst_fps) > 1.0e-3 and arr.shape[0] > 1:
        n_src = arr.shape[0]
        n_dst = max(2, int(round((n_src - 1) * dst_fps / src_fps)) + 1)
        t_src = np.linspace(0.0, 1.0, n_src, dtype=np.float32)
        t_dst = np.linspace(0.0, 1.0, n_dst, dtype=np.float32)
        rp = np.stack([np.interp(t_dst, t_src, root_pos[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        rq = _quat_slerp_seq(root_quat, t_src, t_dst)
        jp = np.stack([np.interp(t_dst, t_src, joint_pos[:, c]) for c in range(29)], axis=-1).astype(np.float32)
        root_pos, root_quat, joint_pos = rp, rq, jp

    if joint_pos.shape[0] > max_frames:
        root_pos = root_pos[:max_frames]
        root_quat = root_quat[:max_frames]
        joint_pos = joint_pos[:max_frames]

    # Center XY at frame 0 (preserve real vertical trajectory Z!)
    root_pos[:, 0] -= root_pos[0, 0]
    root_pos[:, 1] -= root_pos[0, 1]
    return compute_g1_fk_npz(root_pos, root_quat, joint_pos, fps=dst_fps)


def convert_omniretarget_npz(
    src_npz_path: str | Path,
    dst_fps: int = 50,
    max_frames: int = 1200,
) -> dict[str, np.ndarray]:
    """Convert real OmniRetarget_Dataset Unitree G1 NPZ (`qpos [T, 36|43]`) to canonical 50 Hz NPZ.

    OmniRetarget qpos layout:
      - [0:4]:   robot root quat [qw, qx, qy, qz]
      - [4:7]:   robot root pos  [x, y, z]
      - [7:36]:  Unitree G1 29-DoF joint positions
      - [36:40]: (optional) real paired object quat [qw, qx, qy, qz]
      - [40:43]: (optional) real paired object pos  [x, y, z]
    """
    with np.load(src_npz_path, allow_pickle=True) as d:
        src_fps = float(d["fps"].item()) if "fps" in d else 30.0
        qpos = np.asarray(d["qpos"], dtype=np.float32)

    if qpos.ndim != 2 or qpos.shape[1] < 36:
        raise ValueError(f"Unexpected OmniRetarget qpos shape {qpos.shape} in {src_npz_path}")

    root_quat = qpos[:, 0:4].copy()
    root_pos = qpos[:, 4:7].copy()
    joint_pos = qpos[:, 7:36].copy()
    has_obj = qpos.shape[1] >= 43
    obj_quat = qpos[:, 36:40].copy() if has_obj else None
    obj_pos = qpos[:, 40:43].copy() if has_obj else None

    # OmniRetarget README contract guarantees [qw, qx, qy, qz] order
    root_quat /= np.linalg.norm(root_quat, axis=-1, keepdims=True).clip(1.0e-8)

    if abs(src_fps - dst_fps) > 1.0e-3 and qpos.shape[0] > 1:
        n_src = qpos.shape[0]
        n_dst = max(2, int(round((n_src - 1) * dst_fps / src_fps)) + 1)
        t_src = np.linspace(0.0, 1.0, n_src, dtype=np.float32)
        t_dst = np.linspace(0.0, 1.0, n_dst, dtype=np.float32)
        root_pos = np.stack([np.interp(t_dst, t_src, root_pos[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        root_quat = _quat_slerp_seq(root_quat, t_src, t_dst)
        joint_pos = np.stack([np.interp(t_dst, t_src, joint_pos[:, c]) for c in range(29)], axis=-1).astype(np.float32)
        if has_obj and obj_pos is not None and obj_quat is not None:
            obj_pos = np.stack([np.interp(t_dst, t_src, obj_pos[:, c]) for c in range(3)], axis=-1).astype(np.float32)
            obj_quat = _quat_slerp_seq(obj_quat, t_src, t_dst)

    if joint_pos.shape[0] > max_frames:
        root_pos = root_pos[:max_frames]
        root_quat = root_quat[:max_frames]
        joint_pos = joint_pos[:max_frames]
        if has_obj and obj_pos is not None and obj_quat is not None:
            obj_pos = obj_pos[:max_frames]
            obj_quat = obj_quat[:max_frames]

    # Shift both robot & real object XY by the SAME frame-0 root offset (preserves exact relative geometry!)
    xy0 = root_pos[0, 0:2].copy()
    root_pos[:, 0:2] -= xy0
    extra: dict[str, Any] = {}
    if has_obj and obj_pos is not None and obj_quat is not None:
        obj_pos[:, 0:2] -= xy0
        dt = 1.0 / float(dst_fps)
        obj_lin_vel = np.gradient(obj_pos, dt, axis=0).astype(np.float32)
        extra["object_pos_w"] = obj_pos.astype(np.float32)
        extra["object_quat_w"] = obj_quat.astype(np.float32)
        extra["object_lin_vel_w"] = obj_lin_vel

    npz = compute_g1_fk_npz(root_pos, root_quat, joint_pos, fps=dst_fps, extra=extra)

    # Derive real hand-object contact flags strictly from true hand-to-real-object proximity
    if has_obj and "object_pos_w" in npz:
        from bemimic.envs.g1_constants import IDX_L_WRIST, IDX_R_WRIST

        lw_d = np.linalg.norm(npz["body_pos_w"][:, IDX_L_WRIST] - npz["object_pos_w"], axis=-1)
        rw_d = np.linalg.norm(npz["body_pos_w"][:, IDX_R_WRIST] - npz["object_pos_w"], axis=-1)
        npz["object_contact"] = np.stack([(lw_d < 0.40), (rw_d < 0.40)], axis=-1).astype(np.float32)

    return npz
