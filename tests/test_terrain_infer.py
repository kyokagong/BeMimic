"""Unit tests for PartyMimic automatic contact-based terrain inference (terrain_infer.py)."""

from __future__ import annotations

import numpy as np

from bemimic.data.terrain_infer import (
    KIND_FOOT_BOX,
    KIND_SEAT_BOX,
    MAX_INFERRED_BOXES,
    infer_terrain_boxes_from_clip,
)
from bemimic.envs.g1_constants import IDX_L_ANKLE, IDX_L_WRIST, IDX_PELVIS, IDX_R_ANKLE, IDX_R_WRIST


def test_terrain_infer_detects_50cm_climb_box_and_seat() -> None:
    T = 150
    bp = np.zeros((T, 14, 3), dtype=np.float32)
    # Standing on floor z=0 for first 50 frames
    bp[:50, IDX_L_ANKLE] = [0.0, 0.12, 0.045]
    bp[:50, IDX_R_ANKLE] = [0.0, -0.12, 0.045]
    bp[:50, IDX_PELVIS] = [0.0, 0.0, 0.78]
    # Step up onto 50cm box at x=0.80 during frames 60..110
    bp[50:60, IDX_L_ANKLE] = np.linspace([0.0, 0.12, 0.045], [0.80, 0.12, 0.545], 10)
    bp[50:60, IDX_R_ANKLE] = np.linspace([0.0, -0.12, 0.045], [0.80, -0.12, 0.545], 10)
    bp[50:60, IDX_PELVIS] = np.linspace([0.0, 0.0, 0.78], [0.80, 0.0, 1.28], 10)
    bp[60:110, IDX_L_ANKLE] = [0.80, 0.12, 0.545]
    bp[60:110, IDX_R_ANKLE] = [0.80, -0.12, 0.545]
    bp[60:110, IDX_PELVIS] = [0.80, 0.0, 1.28]
    # Sit down at x=-0.70, pelvis z=0.48, feet on ground for frames 120..150
    bp[110:120, IDX_PELVIS] = np.linspace([0.80, 0.0, 1.28], [-0.70, 0.0, 0.48], 10)
    bp[110:120, IDX_L_ANKLE] = np.linspace([0.80, 0.12, 0.545], [-0.50, 0.12, 0.045], 10)
    bp[110:120, IDX_R_ANKLE] = np.linspace([0.80, -0.12, 0.545], [-0.50, -0.12, 0.045], 10)
    bp[120:, IDX_PELVIS] = [-0.70, 0.0, 0.48]
    bp[120:, IDX_L_ANKLE] = [-0.50, 0.12, 0.045]
    bp[120:, IDX_R_ANKLE] = [-0.50, -0.12, 0.045]
    # Keep all other upper bodies above pelvis so they don't collide
    for b in range(14):
        if b not in (IDX_L_ANKLE, IDX_R_ANKLE, IDX_PELVIS):
            bp[:, b] = bp[:, IDX_PELVIS] + np.array([0.0, 0.0, 0.25], dtype=np.float32)

    bl = np.gradient(bp, 1.0 / 50.0, axis=0).astype(np.float32)
    boxes, stats = infer_terrain_boxes_from_clip(bp, bl)
    assert 2 <= boxes.shape[0] <= MAX_INFERRED_BOXES
    kinds = set(boxes[:, 6].astype(int).tolist())
    assert KIND_FOOT_BOX in kinds and KIND_SEAT_BOX in kinds
    assert stats["max_top_z"] >= 0.45
