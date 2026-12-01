"""M3: Dual-Branch Policy Actor pi_theta with Posture-Gated ref_skip (6.23M / 31.34M)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import PreLNResBlock


class DualBranchActor(nn.Module):
    """M3: 50 Hz dual-branch Pre-LN ResMLP Actor with posture-gated ref_skip.

    Branch 1 (1180D): [o_hist(990), h_env(128), sg[v_hat](3), s_inter(27), e_err(32)]
    Branch 2 (643D):  [o_t(99), m_local(256), m_goal(256), e_err(32)]
    Output (29D):     a = clip(delta_a + gate(e_tilt) * q_ref_skip)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        wb = cfg.actor_branch_hidden
        wt = cfg.actor_trunk_hidden

        self.branch1 = nn.Sequential(
            nn.Linear(cfg.actor_branch1_dim, wb),
            nn.LayerNorm(wb),
            nn.Mish(),
        )
        self.branch2 = nn.Sequential(
            nn.Linear(cfg.actor_branch2_dim, wb),
            nn.LayerNorm(wb),
            nn.Mish(),
        )
        self.fuse = nn.Linear(2 * wb, wt)
        self.blocks = nn.ModuleList([PreLNResBlock(wt, act="mish") for _ in range(cfg.actor_blocks)])
        self.out_ln = nn.LayerNorm(wt)
        self.out_proj = nn.Linear(wt, cfg.num_joints)
        # Small init on residual action head so Step-0 ref_skip starts smoothly standing
        nn.init.uniform_(self.out_proj.weight, -1.0e-3, 1.0e-3)
        nn.init.zeros_(self.out_proj.bias)

        # Running proprio input normalizer (99D per frame -> broadcasts over 10-frame o_hist 990D)
        # Stored as buffers so ONNX export automatically includes exact normalization!
        self.register_buffer("obs_mean", torch.zeros(cfg.proprio_step_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(cfg.proprio_step_dim, dtype=torch.float32))
        self.register_buffer("obs_norm_count", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update_obs_norm(self, o_t: torch.Tensor, momentum: float = 0.01) -> None:
        """Update O(1) running stats for proprioceptive observations o_t (99D)."""
        x = o_t.detach().float().reshape(-1, self.cfg.proprio_step_dim)
        b_mean = x.mean(dim=0)
        b_std = x.std(dim=0, unbiased=False).clamp_min(0.05)
        if self.obs_norm_count.item() == 0:
            self.obs_mean.copy_(b_mean)
            self.obs_std.copy_(b_std)
        else:
            self.obs_mean.lerp_(b_mean, momentum)
            self.obs_std.lerp_(b_std, momentum)
        self.obs_norm_count.add_(1)

    def _norm_o_t(self, o_t: torch.Tensor) -> torch.Tensor:
        mean = self.obs_mean.to(o_t.dtype)
        std = self.obs_std.clamp_min(0.05).to(o_t.dtype)
        return ((o_t - mean) / std).clamp(-8.0, 8.0)

    def _norm_o_hist(self, o_hist: torch.Tensor) -> torch.Tensor:
        B = o_hist.shape[0]
        h3 = o_hist.reshape(B, self.cfg.proprio_history_len, self.cfg.proprio_step_dim)
        mean = self.obs_mean.to(o_hist.dtype).view(1, 1, -1)
        std = self.obs_std.clamp_min(0.05).to(o_hist.dtype).view(1, 1, -1)
        return ((h3 - mean) / std).clamp(-8.0, 8.0).reshape(B, -1)

    def compute_skip_gate(self, e_tilt: torch.Tensor) -> torch.Tensor:
        """Posture gate ``exp(-e_tilt^2 / sigma^2)``: ~1 when upright, ->0 when fallen."""
        if not self.cfg.use_gated_ref_skip:
            return torch.ones_like(e_tilt).unsqueeze(-1)
        denom = self.cfg.ref_skip_tilt_sigma ** 2  # 0.25
        return torch.exp(-(e_tilt.pow(2)) / denom).unsqueeze(-1)

    def forward(
        self,
        o_hist: torch.Tensor,
        h_env: torch.Tensor,
        v_hat: torch.Tensor,
        s_inter: torch.Tensor,
        o_t: torch.Tensor,
        m_local: torch.Tensor,
        m_goal: torch.Tensor,
        e_err: torch.Tensor,
        e_tilt: torch.Tensor | None = None,
        q_ref_skip: torch.Tensor | None = None,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        o_hist_n = self._norm_o_hist(o_hist)
        o_t_n = self._norm_o_t(o_t)
        b1_in = torch.cat([o_hist_n, h_env, v_hat.detach(), s_inter, e_err], dim=-1)
        if self.cfg.use_tau_cmd:
            if tau_cmd is None:
                tau_in = torch.zeros((o_t.shape[0], 1), device=o_t.device, dtype=o_t.dtype)
            else:
                tau_in = tau_cmd.to(o_t.dtype)
                if tau_in.ndim == 1:
                    tau_in = tau_in.unsqueeze(-1)
            b2_in = torch.cat([o_t_n, m_local, m_goal, e_err, tau_in], dim=-1)
        else:
            tau_in = None
            b2_in = torch.cat([o_t_n, m_local, m_goal, e_err], dim=-1)
        h = self.fuse(torch.cat([self.branch1(b1_in), self.branch2(b2_in)], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        delta_a = 4.0 * torch.tanh(self.out_proj(F.mish(self.out_ln(h))) / 4.0)
        if q_ref_skip is not None:
            if e_tilt is None:
                gate = torch.ones((delta_a.shape[0], 1), device=delta_a.device, dtype=delta_a.dtype)
            else:
                gate = self.compute_skip_gate(e_tilt).to(delta_a.dtype)
            if tau_in is not None:
                # Plan C: Env 1 (tau=0.01) keeps skip_gate ~1.0; Env 2 (tau=1.0) zeros skip_gate to free get-up DoFs
                gate = gate * (1.0 - tau_in.to(delta_a.dtype)).clamp(0.0, 1.0)
            action = delta_a + gate * q_ref_skip.to(delta_a.dtype)
        else:
            action = delta_a
        return action.clamp(-6.0, 6.0)
