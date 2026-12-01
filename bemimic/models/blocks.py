"""Shared neural building blocks for BeMimic M1-M10."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreLNResBlock(nn.Module):
    """Pre-LayerNorm single-projection residual block: ``x + Linear(Mish(LN(x)))``."""

    def __init__(self, width: int, act: str = "mish") -> None:
        super().__init__()
        self.ln = nn.LayerNorm(width)
        self.fc = nn.Linear(width, width)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.mish(h) if self.act == "mish" else F.silu(h)
        return x + self.fc(h)


class LinearLNSiLU(nn.Module):
    """Standard MLP block: ``SiLU(LN(Linear(x)))``."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.ln(self.fc(x)))


def project_to_sphere(z: torch.Tensor, radius: float = 16.0, eps: float = 1.0e-8) -> torch.Tensor:
    """L2-normalize latent vectors onto hypersphere ``S^{d-1}(radius)``."""
    return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(eps) * radius


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
