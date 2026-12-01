"""M8: CPR Discriminator D_chi (0.49M / 2.56M), M9: Q_CPR (2x, 2.20M / 9.64M),
and M10: Q_AUX Hardware Safety Critic (2x, 2.20M / 9.64M).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import LinearLNSiLU, PreLNResBlock


class CPRDiscriminator(nn.Module):
    """M8: Conditional motion prior discriminator (includes fall-getup & carry mocap positives)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        w = cfg.disc_hidden
        layers: list[nn.Module] = [LinearLNSiLU(cfg.disc_input_dim, w)]
        for _ in range(cfg.disc_layers - 1):
            layers.append(LinearLNSiLU(w, w))
        self.trunk = nn.Sequential(*layers)
        self.out_proj = nn.Linear(w, 1)

    def forward(self, x_wm: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.trunk(torch.cat([x_wm, z_t], dim=-1))).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, x_wm: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Log-odds human-likeness reward r_CPR = log p - log(1-p) = logit, clipped for stability."""
        return self.forward(x_wm, z_t).clamp(-5.0, 5.0)


class _ResCriticMember(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        w = cfg.critic_hidden
        self.in_proj = nn.Linear(cfg.critic_input_dim, w)
        self.blocks = nn.ModuleList([PreLNResBlock(w, act="mish") for _ in range(cfg.critic_blocks)])
        self.out_ln = nn.LayerNorm(w)
        self.out_proj = nn.Linear(w, 1)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(inp)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.mish(self.out_ln(h))).squeeze(-1)


class CriticEnsemble(nn.Module):
    """M9 (Q_CPR) / M10 (Q_AUX): 2-member pessimistic Q-critic with optional v_clip_raw."""

    def __init__(self, cfg: ModelConfig, clip_range: tuple[float, float] = (-50.0, 50.0)) -> None:
        super().__init__()
        self.cfg = cfg
        self.clip_range = clip_range
        self.members = nn.ModuleList([_ResCriticMember(cfg) for _ in range(cfg.critic_ensemble)])

    def _pack(
        self,
        x_wm: torch.Tensor,
        h_priv: torch.Tensor,
        a_t: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cfg.use_tau_cmd:
            if tau_cmd is None:
                tau_in = torch.zeros((x_wm.shape[0], 1), device=x_wm.device, dtype=x_wm.dtype)
            else:
                tau_in = tau_cmd.to(x_wm.dtype)
                if tau_in.ndim == 1:
                    tau_in = tau_in.unsqueeze(-1)
            return torch.cat([x_wm, h_priv, a_t, z_g, tau_in], dim=-1)
        return torch.cat([x_wm, h_priv, a_t, z_g], dim=-1)

    def forward_all(
        self,
        x_wm: torch.Tensor,
        h_priv: torch.Tensor,
        a_t: torch.Tensor,
        z_g: torch.Tensor,
        v_clip_raw: bool = True,
        tau_cmd: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        inp = self._pack(x_wm, h_priv, a_t, z_g, tau_cmd=tau_cmd)
        outs = [m(inp) for m in self.members]
        if v_clip_raw:
            lo, hi = self.clip_range
            outs = [o.clamp(lo, hi) for o in outs]
        return outs

    def pessimistic_q(
        self,
        x_wm: torch.Tensor,
        h_priv: torch.Tensor,
        a_t: torch.Tensor,
        z_g: torch.Tensor,
        v_clip_raw: bool = True,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outs = self.forward_all(x_wm, h_priv, a_t, z_g, v_clip_raw=v_clip_raw, tau_cmd=tau_cmd)
        return torch.stack(outs, dim=0).min(dim=0).values
