"""M1: Perception, Velocity Estimator, and Deployment LOGO Anchor Head (E_eta, ~0.48M)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import LinearLNSiLU, project_to_sphere


class PerceptionEncoder(nn.Module):
    """M1: Depth (8x18x32) CNN+GRU + LiDAR (103D) MLP -> h^env(128D) + v_hat(3D) + z_tilde(256D)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sphere_radius = cfg.sphere_radius

        # 3-layer Conv2d over 1x18x32 -> (32, 3, 4) = 384 -> 128
        self.depth_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.depth_proj = LinearLNSiLU(32 * 3 * 4, cfg.env_feat_dim)
        self.depth_gru = nn.GRU(input_size=cfg.env_feat_dim, hidden_size=cfg.env_feat_dim, batch_first=True)

        # LiDAR 103D -> 128 -> 128
        self.lidar_mlp = nn.Sequential(
            LinearLNSiLU(cfg.lidar_dim, cfg.env_feat_dim),
            LinearLNSiLU(cfg.env_feat_dim, cfg.env_feat_dim),
        )

        # Modality fusion 256 -> 128
        self.fusion = LinearLNSiLU(2 * cfg.env_feat_dim, cfg.env_feat_dim)

        # Velocity head: [o_t(99), h^env(128)] = 227 -> 256 -> 128 -> 3
        vel_in = cfg.proprio_step_dim + cfg.env_feat_dim
        self.vel_head = nn.Sequential(
            LinearLNSiLU(vel_in, 256),
            LinearLNSiLU(256, 128),
            nn.Linear(128, 3),
        )

        # Deployment LOGO anchor head ObsZ: [o_t(99), h^env(128), s^inter(27)] = 254 -> 256 -> 256
        obsz_in = cfg.proprio_step_dim + cfg.env_feat_dim + cfg.inter_dim
        self.obsz_head = nn.Sequential(
            LinearLNSiLU(obsz_in, 256),
            nn.Linear(256, cfg.latent_dim),
        )

    def forward(
        self,
        depth_8f: torch.Tensor,
        lidar_103: torch.Tensor,
        o_t: torch.Tensor,
        s_inter: torch.Tensor,
        modality_dropout_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode 8-frame depth + LiDAR + proprio + interaction into ``(h_env, v_hat, z_tilde)``."""
        B, T, H, W = depth_8f.shape
        x_img = depth_8f.reshape(B * T, 1, H, W)
        feat = self.depth_cnn(x_img).flatten(1)
        feat = self.depth_proj(feat).reshape(B, T, -1)
        gru_out, _ = self.depth_gru(feat)
        h_depth = gru_out[:, -1]

        h_lidar = self.lidar_mlp(lidar_103)

        if self.training and modality_dropout_prob > 0.0:
            # Drop either depth or LiDAR randomly (never both simultaneously) for modality robustness
            u = torch.rand((B, 1), device=depth_8f.device)
            drop_depth = u < (0.5 * modality_dropout_prob)
            drop_lidar = (u >= (0.5 * modality_dropout_prob)) & (u < modality_dropout_prob)
            h_depth = torch.where(drop_depth, torch.zeros_like(h_depth), h_depth)
            h_lidar = torch.where(drop_lidar, torch.zeros_like(h_lidar), h_lidar)

        h_env = self.fusion(torch.cat([h_depth, h_lidar], dim=-1))
        v_hat = self.vel_head(torch.cat([o_t, h_env], dim=-1))
        z_raw = self.obsz_head(torch.cat([o_t, h_env, s_inter], dim=-1))
        z_tilde = project_to_sphere(z_raw, radius=self.sphere_radius)
        return h_env, v_hat, z_tilde
