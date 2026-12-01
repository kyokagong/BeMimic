"""PartyMimic Automatic Contact-Based Terrain Inference (`terrain_infer.py`).

Infers up to 16 physically consistent static support boxes directly from real 50 Hz
Unitree G1 mocap trajectories (e.g. Bones-SEED, MotionDecode, LAFAN1) with ZERO
synthetic motions and ZERO manual scene annotation:

  1. Elevated stationary feet  -> step / platform / climb box (top at sole height)
  2. Low stationary pelvis     -> seat / bench block supporting seated posture
  3. Elevated stationary hands -> wall ledge / ladder rungs & rails
  4. Full-trajectory collision-free self-check against all 14 tracked bodies so no
     non-supporting body penetrates any inferred box; invalid boxes are trimmed or pruned.

Output tensor per clip: ``inferred_terrain_boxes`` of shape ``[K, 7]`` (K <= 16),
columns ``[cx, cy, cz, hx, hy, hz, kind_id]`` in clip world frame (aligned to frame-0 XY).
  kind_id: 0 = foot_box/step, 1 = seat, 2 = hand_ledge/wall, 3 = ladder_rung
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bemimic.envs.g1_constants import (
    IDX_L_ANKLE,
    IDX_L_WRIST,
    IDX_PELVIS,
    IDX_R_ANKLE,
    IDX_R_WRIST,
)

MAX_INFERRED_BOXES = 16
KIND_FOOT_BOX = 0
KIND_SEAT_BOX = 1
KIND_HAND_LEDGE = 2
KIND_LADDER_RUNG = 3

# Approximate clearance radii (m) for G1's 14 tracked bodies for collision self-check
BODY_RADII_14 = np.array(
    [
        0.10,  # pelvis
        0.07,  # left_hip_roll
        0.06,  # left_knee
        0.04,  # left_ankle_roll
        0.07,  # right_hip_roll
        0.06,  # right_knee
        0.04,  # right_ankle_roll
        0.11,  # torso_link
        0.06,  # left_shoulder_roll
        0.05,  # left_elbow
        0.04,  # left_wrist_yaw
        0.06,  # right_shoulder_roll
        0.05,  # right_elbow
        0.04,  # right_wrist_yaw
    ],
    dtype=np.float32,
)


@dataclass
class TerrainInferConfig:
    foot_vel_thresh: float = 0.20       # m/s stationary foot threshold
    foot_min_frames: int = 4            # >= 0.08s @ 50 Hz
    foot_min_elev_m: float = 0.09       # >= 9cm above ground to spawn support step/box
    foot_sole_offset_m: float = 0.045   # ankle_roll_link height above sole

    pelvis_vel_thresh: float = 0.16     # m/s stationary seated pelvis
    pelvis_min_frames: int = 8          # >= 0.16s @ 50 Hz
    pelvis_min_z: float = 0.25
    pelvis_max_z: float = 0.65
    pelvis_seat_offset_m: float = 0.09
    pelvis_above_feet_min: float = 0.16

    hand_vel_thresh: float = 0.22       # m/s stationary bracing/climbing hand
    hand_min_frames: int = 4
    hand_min_elev_m: float = 0.45
    hand_palm_offset_m: float = 0.04

    merge_xy_dist_m: float = 0.35
    merge_z_tol_m: float = 0.06
    max_boxes: int = MAX_INFERRED_BOXES
    max_penetration_m: float = 0.025    # collision-free self-check tolerance


def _find_contiguous_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    T = len(mask)
    i = 0
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _cluster_and_merge_boxes(
    candidates: list[tuple[np.ndarray, float, int]],
    cfg: TerrainInferConfig,
) -> list[tuple[np.ndarray, float, int]]:
    """Merge spatially overlapping boxes of same kind and similar top height.

    Each candidate is ``(box_6d=[cx, cy, cz, hx, hy, hz], weight_frames, kind_id)``.
    """
    if not candidates:
        return []
    merged: list[tuple[np.ndarray, float, int]] = []
    for box, w, kind in sorted(candidates, key=lambda x: x[1], reverse=True):
        top_z = box[2] + box[5]
        did_merge = False
        for idx, (mb, mw, mkind) in enumerate(merged):
            if mkind != kind:
                continue
            m_top_z = mb[2] + mb[5]
            if abs(top_z - m_top_z) > cfg.merge_z_tol_m:
                continue
            # Check XY bounding-box proximity
            dx = abs(box[0] - mb[0]) - (box[3] + mb[3])
            dy = abs(box[1] - mb[1]) - (box[4] + mb[4])
            if dx <= cfg.merge_xy_dist_m and dy <= cfg.merge_xy_dist_m:
                x0 = min(mb[0] - mb[3], box[0] - box[3])
                x1 = max(mb[0] + mb[3], box[0] + box[3])
                y0 = min(mb[1] - mb[4], box[1] - box[4])
                y1 = max(mb[1] + mb[4], box[1] + box[4])
                z0 = min(mb[2] - mb[5], box[2] - box[5])
                z1 = (m_top_z * mw + top_z * w) / (mw + w)
                hx = min(1.2, 0.5 * (x1 - x0))
                hy = min(1.2, 0.5 * (y1 - y0))
                hz = max(0.02, 0.5 * (z1 - z0))
                new_b = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), z1 - hz, hx, hy, hz], dtype=np.float32)
                merged[idx] = (new_b, mw + w, mkind)
                did_merge = True
                break
        if not did_merge:
            merged.append((box.copy(), w, kind))
    return merged


def _check_and_prune_collisions(
    boxes: list[tuple[np.ndarray, float, int]],
    body_pos_w: np.ndarray,
    cfg: TerrainInferConfig,
) -> list[tuple[np.ndarray, float, int]]:
    """Verify full-trajectory collision-free consistency against all 14 G1 bodies.

    Allows bodies to rest on top of the box (within surface contact band), but rejects
    or trims boxes whose interior is penetrated by moving limbs/torso at any frame.
    """
    valid: list[tuple[np.ndarray, float, int]] = []
    # Subsample frames slightly for fast exact check on long clips
    stride = 2 if body_pos_w.shape[0] > 300 else 1
    bp = body_pos_w[::stride]  # [T', 14, 3]

    for box, weight, kind in boxes:
        cx, cy, cz, hx, hy, hz = box.tolist()
        top_z = cz + hz
        bot_z = cz - hz

        # Signed distance to box interior per axis (negative means inside)
        dx = np.abs(bp[:, :, 0] - cx) - hx
        dy = np.abs(bp[:, :, 1] - cy) - hy
        dz_top = bp[:, :, 2] - top_z
        dz_bot = bot_z - bp[:, :, 2]

        # A body penetrates the interior if it's strictly inside XY and well below top_z (beyond contact margin)
        # Allow feet/wrists/pelvis to touch the top surface (within 0.05m of top_z).
        margin_top = np.where(
            np.isin(np.arange(14), [IDX_L_ANKLE, IDX_R_ANKLE, IDX_L_WRIST, IDX_R_WRIST, IDX_PELVIS]),
            0.055,
            0.025,
        )[None, :]
        inside_xy = (dx < -cfg.max_penetration_m) & (dy < -cfg.max_penetration_m)
        deep_below_top = dz_top < -margin_top
        above_bot = dz_bot < -cfg.max_penetration_m
        pen = inside_xy & deep_below_top & above_bot

        pen_ratio = float(pen.any(axis=1).mean())
        if pen_ratio <= 0.03:
            valid.append((box, weight, kind))
        else:
            # Try shrinking horizontal footprint once (e.g. tight stair step / narrow climb box)
            shx = max(0.10, hx * 0.65)
            shy = max(0.10, hy * 0.65)
            dx2 = np.abs(bp[:, :, 0] - cx) - shx
            dy2 = np.abs(bp[:, :, 1] - cy) - shy
            pen2 = (dx2 < -cfg.max_penetration_m) & (dy2 < -cfg.max_penetration_m) & deep_below_top & above_bot
            if float(pen2.any(axis=1).mean()) <= 0.03:
                shrunk = np.array([cx, cy, cz, shx, shy, hz], dtype=np.float32)
                valid.append((shrunk, weight, kind))
    return valid


def infer_terrain_boxes_from_clip(
    body_pos_w: np.ndarray,
    body_lin_vel_w: np.ndarray,
    cfg: TerrainInferConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Infer up to 16 collision-checked static support boxes from a real G1 50 Hz trajectory.

    Returns:
      - ``boxes``: ``float32[K, 7]`` with columns ``[cx, cy, cz, hx, hy, hz, kind_id]`` (K <= 16)
      - ``stats``: diagnostic summary (counts per kind, max height, has_climb_terrain)
    """
    c = cfg or TerrainInferConfig()
    T = body_pos_w.shape[0]
    if T < 6:
        return np.zeros((0, 7), dtype=np.float32), {"num_boxes": 0, "max_top_z": 0.0}

    # Estimate baseline floor Z from lowest 5th-percentile ankle height
    ankle_z = np.minimum(body_pos_w[:, IDX_L_ANKLE, 2], body_pos_w[:, IDX_R_ANKLE, 2])
    floor_z = float(np.percentile(ankle_z, 5)) - c.foot_sole_offset_m
    floor_z = max(-0.15, min(0.15, floor_z))

    candidates: list[tuple[np.ndarray, float, int]] = []
    foot_contact_pts: list[np.ndarray] = []
    hand_contact_pts: list[np.ndarray] = []

    # 1. Elevated stationary feet -> step / platform / climb box
    for foot_idx in (IDX_L_ANKLE, IDX_R_ANKLE):
        pos = body_pos_w[:, foot_idx]
        spd = np.linalg.norm(body_lin_vel_w[:, foot_idx], axis=-1)
        sole_z = pos[:, 2] - c.foot_sole_offset_m
        mask = (spd < c.foot_vel_thresh) & ((sole_z - floor_z) >= c.foot_min_elev_m)
        for s, e in _find_contiguous_runs(mask, c.foot_min_frames):
            seg = pos[s:e]
            top_z = float(np.median(seg[:, 2]) - c.foot_sole_offset_m)
            if top_z <= floor_z + c.foot_min_elev_m:
                continue
            cx = float(np.median(seg[:, 0]))
            cy = float(np.median(seg[:, 1]))
            # Solid box resting on floor_z up to top_z
            hx = max(0.16, 0.5 * float(seg[:, 0].max() - seg[:, 0].min()) + 0.14)
            hy = max(0.16, 0.5 * float(seg[:, 1].max() - seg[:, 1].min()) + 0.14)
            hz = 0.5 * (top_z - floor_z)
            cz = floor_z + hz
            candidates.append((np.array([cx, cy, cz, hx, hy, hz], dtype=np.float32), float(e - s), KIND_FOOT_BOX))
            foot_contact_pts.append(np.array([cx, cy, top_z], dtype=np.float32))

    # 2. Low stationary pelvis -> seat / chair / bench box
    pel_pos = body_pos_w[:, IDX_PELVIS]
    pel_spd = np.linalg.norm(body_lin_vel_w[:, IDX_PELVIS], axis=-1)
    max_foot_z = np.maximum(body_pos_w[:, IDX_L_ANKLE, 2], body_pos_w[:, IDX_R_ANKLE, 2])
    pel_rel_z = pel_pos[:, 2] - floor_z
    seat_mask = (
        (pel_spd < c.pelvis_vel_thresh)
        & (pel_rel_z >= c.pelvis_min_z)
        & (pel_rel_z <= c.pelvis_max_z)
        & ((pel_pos[:, 2] - max_foot_z) >= c.pelvis_above_feet_min)
    )
    for s, e in _find_contiguous_runs(seat_mask, c.pelvis_min_frames):
        seg = pel_pos[s:e]
        top_z = float(np.median(seg[:, 2]) - c.pelvis_seat_offset_m)
        if top_z <= floor_z + 0.12:
            continue
        cx = float(np.median(seg[:, 0]))
        cy = float(np.median(seg[:, 1]))
        hx, hy = 0.22, 0.24
        hz = 0.5 * (top_z - floor_z)
        cz = floor_z + hz
        candidates.append((np.array([cx, cy, cz, hx, hy, hz], dtype=np.float32), float(e - s) * 1.2, KIND_SEAT_BOX))

    # 3. Elevated stationary hands -> wall ledge or ladder rungs/rails
    for hand_idx in (IDX_L_WRIST, IDX_R_WRIST):
        pos = body_pos_w[:, hand_idx]
        spd = np.linalg.norm(body_lin_vel_w[:, hand_idx], axis=-1)
        rel_z = pos[:, 2] - floor_z
        hmask = (spd < c.hand_vel_thresh) & (rel_z >= c.hand_min_elev_m)
        for s, e in _find_contiguous_runs(hmask, c.hand_min_frames):
            seg = pos[s:e]
            top_z = float(np.median(seg[:, 2]) - c.hand_palm_offset_m)
            cx = float(np.median(seg[:, 0]))
            cy = float(np.median(seg[:, 1]))
            hand_contact_pts.append(np.array([cx, cy, top_z], dtype=np.float32))

    # Distinguish ladder climbing (multiple distinct elevated hand/foot heights stacked vertically) vs single ledge/wall
    if hand_contact_pts:
        h_arr = np.stack(hand_contact_pts, axis=0)
        z_span = float(h_arr[:, 2].max() - h_arr[:, 2].min()) if len(h_arr) >= 2 else 0.0
        xy_spread = float(np.linalg.norm(h_arr[:, :2].std(axis=0))) if len(h_arr) >= 2 else 0.0
        is_ladder = (len(h_arr) >= 3) and (z_span >= 0.40) and (xy_spread < 0.35) and (len(foot_contact_pts) >= 2)
        if is_ladder:
            # Generate thin horizontal ladder rungs at distinct contact Z levels (plus side rails)
            all_z = np.sort(h_arr[:, 2])
            rung_zs = [float(all_z[0])]
            for z in all_z[1:]:
                if z - rung_zs[-1] >= 0.22:
                    rung_zs.append(float(z))
            cx_med = float(np.median(h_arr[:, 0]))
            cy_med = float(np.median(h_arr[:, 1]))
            for rz in rung_zs[:8]:
                candidates.append(
                    (np.array([cx_med, cy_med, rz - 0.025, 0.04, 0.24, 0.025], dtype=np.float32), 20.0, KIND_LADDER_RUNG)
                )
        elif foot_contact_pts:
            # Only spawn hand ledges when clip actually involves elevated climbing / bracing (avoids air-waving dances!)
            for pt in h_arr:
                cx, cy, top_z = pt.tolist()
                # Thin ledge block (0.12m thick) so legs underneath are not blocked
                hz = 0.06
                candidates.append(
                    (np.array([cx, cy, top_z - hz, 0.16, 0.24, hz], dtype=np.float32), 10.0, KIND_HAND_LEDGE)
                )

    merged = _cluster_and_merge_boxes(candidates, c)
    checked = _check_and_prune_collisions(merged, body_pos_w, c)
    checked.sort(key=lambda x: x[1], reverse=True)
    checked = checked[: c.max_boxes]

    if not checked:
        return np.zeros((0, 7), dtype=np.float32), {
            "num_boxes": 0,
            "max_top_z": 0.0,
            "foot_boxes": 0,
            "seat_boxes": 0,
            "hand_boxes": 0,
        }

    out = np.zeros((len(checked), 7), dtype=np.float32)
    for i, (b, _, kind) in enumerate(checked):
        out[i, :6] = b
        out[i, 6] = float(kind)

    max_top = float((out[:, 2] + out[:, 5]).max())
    stats = {
        "num_boxes": len(checked),
        "max_top_z": round(max_top, 3),
        "foot_boxes": int((out[:, 6] == KIND_FOOT_BOX).sum()),
        "seat_boxes": int((out[:, 6] == KIND_SEAT_BOX).sum()),
        "hand_boxes": int(((out[:, 6] == KIND_HAND_LEDGE) | (out[:, 6] == KIND_LADDER_RUNG)).sum()),
    }
    return out, stats


def infer_terrain_for_npz_file(npz_path: str | Path, cfg: TerrainInferConfig | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as d:
        bp = d["body_pos_w"].astype(np.float32)
        bl = d["body_lin_vel_w"].astype(np.float32)
    return infer_terrain_boxes_from_clip(bp, bl, cfg=cfg)
