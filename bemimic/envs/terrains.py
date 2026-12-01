"""Procedural 3D terrain curriculum for Unitree G1 in MuJoCo-Warp.

Constructs a single multi-patch MuJoCo terrain arena containing 7 families:
  0. flat          - baseline flat ground (for dances, backflips, flat carry)
  1. rough         - uneven cobblestone/noise ground (2-6 cm)
  2. slope_up      - inclined ramps (6-18 deg)
  3. stairs_up     - ascending staircases (step height 10-20 cm)
  4. stairs_down   - descending staircases (step height 10-20 cm)
  5. climb_boxes   - climbable stepped platforms & ledges (20-55 cm)
  6. gaps_hurdles  - low hurdles / stepping stones / small ditches

Also rasterizes a dense 2D heightmap tensor on GPU for O(1) differentiable/bilinear
11x9 privileged height scans ``m_t`` and local LiDAR elevation queries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np
import torch


TERRAIN_FAMILIES: tuple[str, ...] = (
    "flat",
    "rough",
    "slope",
    "stairs_up",
    "stairs_down",
    "climb_box",
    "hurdles",
)


@dataclass
class TerrainGridSpec:
    num_rows: int = 7          # 7 terrain families
    num_cols: int = 4          # 4 difficulty levels (0.25, 0.50, 0.75, 1.00)
    patch_size_m: float = 8.0  # each tile is 8m x 8m -> 56m x 32m arena
    resolution_m: float = 0.05 # 5 cm heightmap rasterization


class ProceduralTerrainArena:
    """Builds MuJoCo terrain geoms (geom group 5) and a matching GPU heightmap."""

    def __init__(self, spec: TerrainGridSpec | None = None, seed: int = 42) -> None:
        self.spec = spec or TerrainGridSpec()
        self.seed = seed
        self.width_x = self.spec.num_rows * self.spec.patch_size_m
        self.width_y = self.spec.num_cols * self.spec.patch_size_m
        self.origin_x = -0.5 * self.width_x
        self.origin_y = -0.5 * self.width_y

        nx = int(round(self.width_x / self.spec.resolution_m)) + 1
        ny = int(round(self.width_y / self.spec.resolution_m)) + 1
        self.heightmap_np = np.zeros((nx, ny), dtype=np.float32)

        # Spawn centers (row, col) -> (x, y, z_ground)
        self.patch_centers = np.zeros((self.spec.num_rows, self.spec.num_cols, 3), dtype=np.float32)
        self.boxes_meta: list[tuple[float, float, float, float, float, float]] = []  # cx, cy, cz, hx, hy, hz
        self._heightmap_gpu: torch.Tensor | None = None

    def _paint_box(
        self,
        mj_spec: mujoco.MjSpec,
        name: str,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        rgba: tuple[float, float, float, float] = (0.45, 0.48, 0.54, 1.0),
    ) -> None:
        top_z = cz + hz
        g = mj_spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [cx, cy, cz]
        g.size = [hx, hy, hz]
        g.group = 5  # Terrain/object raycast group
        g.contype = 1
        g.conaffinity = 1
        g.friction = [1.0, 0.005, 0.0001]
        g.rgba = list(rgba)

        # Rasterize into 2D heightmap
        res = self.spec.resolution_m
        ix0 = max(0, int(math.floor((cx - hx - self.origin_x) / res)))
        ix1 = min(self.heightmap_np.shape[0] - 1, int(math.ceil((cx + hx - self.origin_x) / res)))
        iy0 = max(0, int(math.floor((cy - hy - self.origin_y) / res)))
        iy1 = min(self.heightmap_np.shape[1] - 1, int(math.ceil((cy + hy - self.origin_y) / res)))
        if ix1 >= ix0 and iy1 >= iy0:
            self.heightmap_np[ix0 : ix1 + 1, iy0 : iy1 + 1] = np.maximum(
                self.heightmap_np[ix0 : ix1 + 1, iy0 : iy1 + 1], top_z
            )
        self.boxes_meta.append((cx, cy, cz, hx, hy, hz))

    def populate_mj_spec(self, mj_spec: mujoco.MjSpec, enable_terrains: bool = True) -> None:
        """Add floor plane + 7x4 procedural terrain patches to ``mj_spec``."""
        # Base ground plane in group 5 so rays hit flat floor too
        floor = mj_spec.worldbody.add_geom()
        floor.name = "terrain_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.pos = [0.0, 0.0, 0.0]
        floor.size = [0.0, 0.0, 0.05]
        floor.group = 5
        floor.contype = 1
        floor.conaffinity = 1
        floor.friction = [1.0, 0.005, 0.0001]
        floor.rgba = [0.22, 0.25, 0.30, 1.0]

        rng = np.random.default_rng(self.seed)
        ps = self.spec.patch_size_m

        for r in range(self.spec.num_rows):
            fam = TERRAIN_FAMILIES[r % len(TERRAIN_FAMILIES)]
            for c in range(self.spec.num_cols):
                diff = (c + 1) / float(self.spec.num_cols)  # 0.25 .. 1.00
                px = self.origin_x + (r + 0.5) * ps
                py = self.origin_y + (c + 0.5) * ps
                # Default spawn slightly back along -X so robot walks +X into obstacles
                spawn_x = px - 2.2
                spawn_y = py
                spawn_z = 0.0

                if enable_terrains:
                    if fam == "flat":
                        pass
                    elif fam == "rough":
                        # 4x4 grid of low random cobblestones (2-6 cm)
                        for gx in range(4):
                            for gy in range(3):
                                h = float(rng.uniform(0.02, 0.02 + 0.04 * diff))
                                bx = px - 1.5 + gx * 1.15
                                by = py - 1.4 + gy * 1.4
                                self._paint_box(
                                    mj_spec, f"rough_{r}_{c}_{gx}_{gy}",
                                    bx, by, h * 0.5, 0.52, 0.64, h * 0.5,
                                    rgba=(0.42, 0.45, 0.50, 1.0),
                                )
                    elif fam == "slope":
                        # Stepped gentle ramp approximation (smooth enough for G1 feet, exact heightmap)
                        n_steps = 8
                        step_h = 0.03 + 0.045 * diff
                        for s in range(n_steps):
                            h = (s + 1) * step_h
                            bx = px - 1.0 + s * 0.45
                            self._paint_box(
                                mj_spec, f"slope_{r}_{c}_{s}",
                                bx, py, h * 0.5, 0.24, 2.8, h * 0.5,
                                rgba=(0.36, 0.48, 0.56, 1.0),
                            )
                    elif fam == "stairs_up":
                        step_h = 0.10 + 0.10 * diff  # 10 - 20 cm
                        for s in range(5):
                            h = (s + 1) * step_h
                            bx = px - 0.8 + s * 0.42
                            self._paint_box(
                                mj_spec, f"stair_up_{r}_{c}_{s}",
                                bx, py, h * 0.5, 0.22, 2.8, h * 0.5,
                                rgba=(0.48, 0.52, 0.60, 1.0),
                            )
                        # Top landing platform
                        top_h = 5 * step_h
                        self._paint_box(
                            mj_spec, f"stair_up_top_{r}_{c}",
                            px + 1.8, py, top_h * 0.5, 0.9, 2.8, top_h * 0.5,
                            rgba=(0.48, 0.52, 0.60, 1.0),
                        )
                    elif fam == "stairs_down":
                        step_h = 0.10 + 0.10 * diff
                        top_h = 4 * step_h
                        # Elevated start pad
                        self._paint_box(
                            mj_spec, f"stair_dn_start_{r}_{c}",
                            px - 2.0, py, top_h * 0.5, 1.0, 2.8, top_h * 0.5,
                            rgba=(0.50, 0.46, 0.56, 1.0),
                        )
                        spawn_z = top_h
                        for s in range(3):
                            h = (3 - s) * step_h
                            bx = px - 0.78 + s * 0.42
                            self._paint_box(
                                mj_spec, f"stair_dn_{r}_{c}_{s}",
                                bx, py, h * 0.5, 0.22, 2.8, h * 0.5,
                                rgba=(0.50, 0.46, 0.56, 1.0),
                            )
                    elif fam == "climb_box":
                        # Two-tier climbable box/platform (0.20m -> 0.55m) directly in front of spawn
                        box_h = 0.20 + 0.35 * diff
                        # Optional lower step for highest tier
                        if box_h > 0.38:
                            self._paint_box(
                                mj_spec, f"climb_pre_{r}_{c}",
                                px - 1.15, py, box_h * 0.25, 0.40, 2.4, box_h * 0.25,
                                rgba=(0.62, 0.48, 0.32, 1.0),
                            )
                        self._paint_box(
                            mj_spec, f"climb_main_{r}_{c}",
                            px + 0.25, py, box_h * 0.5, 1.10, 2.4, box_h * 0.5,
                            rgba=(0.68, 0.52, 0.34, 1.0),
                        )
                    elif fam == "hurdles":
                        # Two spaced hurdles / stepping bars (8 - 22 cm)
                        h = 0.08 + 0.14 * diff
                        for k in range(2):
                            bx = px - 0.6 + k * 1.6
                            self._paint_box(
                                mj_spec, f"hurdle_{r}_{c}_{k}",
                                bx, py, h * 0.5, 0.18, 2.6, h * 0.5,
                                rgba=(0.58, 0.38, 0.38, 1.0),
                            )

                self.patch_centers[r, c] = [spawn_x, spawn_y, spawn_z]

    def to_device(self, device: torch.device) -> None:
        self._heightmap_gpu = torch.from_numpy(self.heightmap_np).to(device)
        self._centers_gpu = torch.from_numpy(self.patch_centers).to(device)

    def sample_heights_bilinear(self, world_xy: torch.Tensor) -> torch.Tensor:
        """Differentiable bilinear heightmap query at arbitrary ``(..., 2)`` world XY coordinates."""
        assert self._heightmap_gpu is not None, "Call to_device() before querying heights."
        hm = self._heightmap_gpu
        nx, ny = hm.shape
        res = self.spec.resolution_m
        safe_xy = torch.nan_to_num(world_xy, nan=0.0, posinf=0.0, neginf=0.0)
        gx = ((safe_xy[..., 0] - self.origin_x) / res).clamp(0.0, float(nx - 1) - 1e-4)
        gy = ((safe_xy[..., 1] - self.origin_y) / res).clamp(0.0, float(ny - 1) - 1e-4)
        x0 = gx.long().clamp(0, nx - 1)
        y0 = gy.long().clamp(0, ny - 1)
        x1 = (x0 + 1).clamp_max(nx - 1)
        y1 = (y0 + 1).clamp_max(ny - 1)
        wx = gx - x0.float()
        wy = gy - y0.float()
        h00 = hm[x0, y0]
        h10 = hm[x1, y0]
        h01 = hm[x0, y1]
        h11 = hm[x1, y1]
        return (1.0 - wx) * ((1.0 - wy) * h00 + wy * h01) + wx * ((1.0 - wy) * h10 + wy * h11)

    def scan_local_11x9(self, root_pos: torch.Tensor, root_yaw: torch.Tensor) -> torch.Tensor:
        """Compute robot heading-aligned 11x9 (99D) local terrain elevation relative to pelvis Z."""
        N = root_pos.shape[0]
        device = root_pos.device
        # 11 forward points [-0.5 .. +1.5 m], 9 lateral points [-0.8 .. +0.8 m]
        xs = torch.linspace(-0.5, 1.5, 11, device=device)
        ys = torch.linspace(-0.8, 0.8, 9, device=device)
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
        lx = grid_x.reshape(1, 99)
        ly = grid_y.reshape(1, 99)
        cy = torch.cos(root_yaw).unsqueeze(-1)
        sy = torch.sin(root_yaw).unsqueeze(-1)
        wx = root_pos[:, 0:1] + cy * lx - sy * ly
        wy = root_pos[:, 1:2] + sy * lx + cy * ly
        h = self.sample_heights_bilinear(torch.stack([wx, wy], dim=-1))  # [N, 99]
        return h - root_pos[:, 2:3]

    def get_spawn_for_skill(
        self,
        skill_ids: torch.Tensor,
        curriculum_level: float = 0.5,
    ) -> torch.Tensor:
        """Map each environment's skill bucket to an appropriate terrain patch spawn ``[N, 3]``."""
        assert hasattr(self, "_centers_gpu")
        N = skill_ids.shape[0]
        device = skill_ids.device
        max_col = max(1, min(self.spec.num_cols, int(round(1 + curriculum_level * (self.spec.num_cols - 1)))))
        cols = torch.randint(0, max_col, (N,), device=device)
        rows = torch.zeros(N, dtype=torch.long, device=device)
        # Skill IDs: 0=loco_dance, 1=flip, 2=climb, 3=carry, 4=recovery
        # loco_dance: 60% flat, 40% rough/slope
        is_loco = skill_ids == 0
        if is_loco.any():
            u = torch.rand(N, device=device)
            rows = torch.where(is_loco & (u >= 0.6) & (u < 0.8), torch.full_like(rows, 1), rows)
            rows = torch.where(is_loco & (u >= 0.8), torch.full_like(rows, 2), rows)
        # flip: flat ground (row 0)
        # climb: stairs_up (3), stairs_down (4), climb_box (5), hurdles (6)
        is_climb = skill_ids == 2
        if is_climb.any():
            climb_rows = torch.randint(3, 7, (N,), device=device)
            rows = torch.where(is_climb, climb_rows, rows)
        # carry: 50% flat (0), 25% rough (1), 25% slope/stairs_up (2..3)
        is_carry = skill_ids == 3
        if is_carry.any():
            u = torch.rand(N, device=device)
            rows = torch.where(is_carry & (u >= 0.5) & (u < 0.75), torch.full_like(rows, 1), rows)
            rows = torch.where(is_carry & (u >= 0.75), torch.randint(2, 4, (N,), device=device), rows)
        # recovery: 60% flat (0), 40% rough/slope/stairs (1..3)
        is_rec = skill_ids == 4
        if is_rec.any():
            u = torch.rand(N, device=device)
            rows = torch.where(is_rec & (u >= 0.6), torch.randint(1, 4, (N,), device=device), rows)

        spawns = self._centers_gpu[rows, cols].clone()
        # Small lateral jitter within patch
        spawns[:, 1] += (torch.rand(N, device=device) - 0.5) * 1.2
        return spawns
