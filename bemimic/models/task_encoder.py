"""M2: Terrain-Free Spherical Task Encoder E_phi + 0-Param LOGO Riemannian LogMap (1.28M / 6.77M)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import PreLNResBlock, project_to_sphere
from bemimic.utils.math3d import spherical_log_map


class SphericalTaskEncoder(nn.Module):
    """M2: Maps 187D terrain-free task state (160 body + 27 s^inter) onto sphere ||z||=16."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sphere_radius = cfg.sphere_radius
        w = cfg.task_hidden
        self.in_proj = nn.Linear(cfg.task_ref_dim, w)
        self.blocks = nn.ModuleList([PreLNResBlock(w, act="mish") for _ in range(cfg.task_blocks)])
        self.out_ln = nn.LayerNorm(w)
        self.out_proj = nn.Linear(w, cfg.latent_dim)

    def forward(self, x_ref_187: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_ref_187)
        for blk in self.blocks:
            h = blk(h)
        z = self.out_proj(F.mish(self.out_ln(h)))
        return project_to_sphere(z, radius=self.sphere_radius)

    def compute_logo_pair(
        self,
        z_anchor: torch.Tensor,
        z_local: torch.Tensor,
        z_goal: torch.Tensor,
        use_logo: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute LOGO tangent-space local & global intent metrics ``(m_local, m_goal)``."""
        if not use_logo:
            # Ablation mode: simple mean / direct coordinates without Riemannian LogMap
            z_mean = project_to_sphere(0.5 * (z_local + z_goal), radius=self.sphere_radius)
            return z_mean, z_mean
        m_loc = spherical_log_map(z_anchor, z_local, radius=self.sphere_radius)
        m_gol = spherical_log_map(z_anchor, z_goal, radius=self.sphere_radius)
        return m_loc, m_gol
