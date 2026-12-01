"""M5: Privileged Terrain & Physics Context Encoder E_omega^priv (0.07M)."""

from __future__ import annotations

import torch
import torch.nn as nn

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import LinearLNSiLU


class PrivilegedEncoder(nn.Module):
    """M5: Compresses [m_t(99), v_sim(3), xi(41)] = 143D -> h^priv(128D) (teacher for M1)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            LinearLNSiLU(cfg.priv_input_dim, cfg.priv_hidden),
            nn.Linear(cfg.priv_hidden, cfg.env_feat_dim),
            nn.LayerNorm(cfg.env_feat_dim),
        )

    def forward(self, m_t: torch.Tensor, v_sim: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([m_t, v_sim, xi], dim=-1))
