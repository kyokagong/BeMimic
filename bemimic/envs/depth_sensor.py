"""Real-time GPU 8x18x32 depth camera powered by ``mujoco_warp.rays`` from Step-0.

Matches P-BFM / BeMimic depth contract:
  - Source grid 36x64 cropped to bottom-center 18x32 (rows [18:36], cols [16:48])
  - Mounted on Unitree G1 ``torso_link`` with downward pitch (~47.6 deg)
  - Raycast strictly against geom group 5 (terrain + carryable boxes) to skip robot self-geoms
  - 8-frame temporal stack sampled every ``depth_update_stride`` control steps (5 steps = 10 Hz, 0.7 s span)
  - Quantized to uint8 [0..255] representing [0..invalid_depth_m] for compact GPU replay storage
"""

from __future__ import annotations

import math

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from bemimic.envs.g1_constants import (
    G1_CAMERA_HFOV_DEG,
    G1_CAMERA_OFFSET_IN_TORSO,
    G1_CAMERA_PITCH_RAD,
    G1_CAMERA_VFOV_DEG,
)
from bemimic.utils.math3d import quat_apply, quat_mul


class WarpDepthCamera:
    """GPU-native batched raycast depth camera for MuJoCo-Warp."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        height: int = 18,
        width: int = 32,
        num_frames: int = 8,
        update_stride: int = 5,
        invalid_depth_m: float = 2.5,
        noise_std_m: float = 0.015,
    ) -> None:
        self.num_envs = num_envs
        self.device = device
        self.height = height
        self.width = width
        self.num_rays = height * width  # 576
        self.num_frames = num_frames
        self.update_stride = update_stride
        self.invalid_depth_m = invalid_depth_m
        self.noise_std_m = noise_std_m

        # Precompute unit ray directions in torso_link frame for cropped bottom-center 18x32 of 36x64
        self.ray_dirs_torso, self.cos_optical_z = self._build_cropped_camera_rays(device)
        self.cam_offset = torch.tensor(G1_CAMERA_OFFSET_IN_TORSO, device=device, dtype=torch.float32)

        # Warp device & persistent buffers (zero per-step allocations)
        wp_dev = f"cuda:{device.index or 0}" if device.type == "cuda" else "cpu"
        self.wp_device = wp_dev
        self._pnt_torch = torch.zeros((num_envs, self.num_rays, 3), device=device, dtype=torch.float32)
        self._vec_torch = torch.zeros((num_envs, self.num_rays, 3), device=device, dtype=torch.float32)
        self._dist_torch = torch.zeros((num_envs, self.num_rays), device=device, dtype=torch.float32)
        self._geomid_torch = torch.full((num_envs, self.num_rays), -1, device=device, dtype=torch.int32)
        self._normal_torch = torch.zeros((num_envs, self.num_rays, 3), device=device, dtype=torch.float32)

        self._bodyexclude_wp = wp.full((self.num_rays,), -1, dtype=wp.int32, device=wp_dev)
        # Only intersect geom group 5 (terrain + carryable boxes)
        from mujoco_warp._src.types import vec6f
        self._geomgroup = vec6f(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

        # Ring buffer storing raw uint8 depth frames for each control step up to (num_frames-1)*stride + 1
        self.history_len = (num_frames - 1) * update_stride + 1  # 36
        self.frame_history = torch.full(
            (num_envs, self.history_len, height, width),
            255,
            device=device,
            dtype=torch.uint8,
        )
        self._latest_frame = torch.full((num_envs, height, width), 255, device=device, dtype=torch.uint8)
        self._step_counter = 0

    def _build_cropped_camera_rays(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local ray directions in torso_link FLU frame (+X forward, +Y left, +Z up)."""
        src_h, src_w = 36, 64
        # Crop [18:36, 16:48] -> 18x32
        rows = torch.arange(18, 18 + self.height, device=device, dtype=torch.float32) + 0.5
        cols = torch.arange(16, 16 + self.width, device=device, dtype=torch.float32) + 0.5
        tan_hfov = math.tan(math.radians(G1_CAMERA_HFOV_DEG * 0.5))
        tan_vfov = math.tan(math.radians(G1_CAMERA_VFOV_DEG * 0.5))

        # Normalized image coords u in [-1, 1] (left to right), v in [-1, 1] (top to bottom)
        u = (cols / src_w) * 2.0 - 1.0
        v = (rows / src_h) * 2.0 - 1.0
        vv, uu = torch.meshgrid(v, u, indexing="ij")

        # Camera FLU frame before pitch: +X optical forward, +Y left (-u), +Z up (-v)
        dx = torch.ones_like(uu)
        dy = -uu * tan_hfov
        dz = -vv * tan_vfov
        dirs_cam = torch.stack([dx, dy, dz], dim=-1).reshape(-1, 3)
        dirs_cam = dirs_cam / torch.linalg.vector_norm(dirs_cam, dim=-1, keepdim=True)
        # Cosine with optical axis (+X) to convert ray distance to optical Z depth
        cos_z = dirs_cam[:, 0].clamp_min(0.2)

        # Rotate by camera downward pitch around local +Y axis
        pitch = G1_CAMERA_PITCH_RAD
        q_pitch = torch.tensor(
            [math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0],
            device=device,
            dtype=torch.float32,
        )
        dirs_torso = quat_apply(q_pitch.expand(dirs_cam.shape[0], 4), dirs_cam)
        return dirs_torso, cos_z

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.frame_history[env_ids] = 255
        self._latest_frame[env_ids] = 255

    @torch.no_grad()
    def render_step(
        self,
        m_wp: mjw.Model,
        d_wp: mjw.Data,
        torso_pos: torch.Tensor,
        torso_quat_wxyz: torch.Tensor,
        force: bool = False,
        add_noise: bool = True,
    ) -> torch.Tensor:
        """Render current 18x32 uint8 depth frame on GPU and shift temporal history."""
        if force or (self._step_counter % self.update_stride == 0):
            # Camera world origin & ray directions
            cam_pos = torso_pos + quat_apply(torso_quat_wxyz, self.cam_offset.expand_as(torso_pos))
            self._pnt_torch.copy_(cam_pos[:, None, :].expand(-1, self.num_rays, -1))
            q_exp = torso_quat_wxyz[:, None, :].expand(-1, self.num_rays, -1)
            d_exp = self.ray_dirs_torso[None, :, :].expand(self.num_envs, -1, -1)
            self._vec_torch.copy_(quat_apply(q_exp, d_exp))

            pnt_wp = wp.from_torch(self._pnt_torch, dtype=wp.vec3f)
            vec_wp = wp.from_torch(self._vec_torch, dtype=wp.vec3f)
            dist_wp = wp.from_torch(self._dist_torch, dtype=wp.float32)
            geomid_wp = wp.from_torch(self._geomid_torch, dtype=wp.int32)
            normal_wp = wp.from_torch(self._normal_torch, dtype=wp.vec3f)

            mjw.rays(
                m_wp,
                d_wp,
                pnt_wp,
                vec_wp,
                self._geomgroup,
                True,
                self._bodyexclude_wp,
                dist_wp,
                geomid_wp,
                normal_wp,
            )
            wp.synchronize_device(self.wp_device)

            # Convert ray distance -> optical Z, replace misses (<0) with invalid_depth_m
            raw_dist = self._dist_torch
            depth_z = torch.where(raw_dist > 0.0, raw_dist * self.cos_optical_z[None, :], self.invalid_depth_m)
            if add_noise and self.noise_std_m > 0.0:
                depth_z = depth_z + torch.randn_like(depth_z) * self.noise_std_m
            depth_z = depth_z.clamp(0.0, self.invalid_depth_m)
            frame_u8 = torch.round((depth_z / self.invalid_depth_m) * 255.0).clamp(0, 255).to(torch.uint8)
            self._latest_frame.copy_(frame_u8.reshape(self.num_envs, self.height, self.width))

        # Roll history by 1 step and write latest frame at index -1
        self.frame_history = torch.roll(self.frame_history, shifts=-1, dims=1)
        self.frame_history[:, -1] = self._latest_frame
        self._step_counter += 1
        return self._latest_frame

    def get_stacked_8frames(self) -> torch.Tensor:
        """Return ``[N, 8, 18, 32]`` float32 normalized depth in ``[0, 1]`` at ages ``[35,30,...,0]``."""
        ages = [self.history_len - 1 - k * self.update_stride for k in reversed(range(self.num_frames))]
        stack_u8 = self.frame_history[:, ages]
        return stack_u8.float() * (1.0 / 255.0)
