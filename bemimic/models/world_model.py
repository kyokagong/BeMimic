"""M4: Semi-Implicit Structured World Model f_omega + d_omega (2.68M / 9.56M).

Features:
  - Input RunningMeanStd normalization + empirical 1-step residual RMS output scaling
    (prevents OOD teleportation & balances position/orientation/velocity across all 182 dims)
  - Strictly local SE(2)-invariant input (380D): [x_body(155), s_inter(27), a_t(29), a_prev(29), m_t(99), xi(41)]
  - Predicts normalized residual u_hat -> delta = u_hat * delta_rms + extreme termination d_hat (1D)
  - Semi-implicit trapezoidal velocity-position drift integration (w = 0.625) strictly in fp32
  - Differentiable analytic SE(2) world root pose integration Phi_{F_t}^{-1}
"""

from __future__ import annotations

import torch
import torch.nn as nn

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import LinearLNSiLU
from bemimic.utils.math3d import rot6d_to_mat


class SemiImplicitWorldModel(nn.Module):
    """M4: Residual-RMS-normalized differentiable proxy dynamics for H=16 BPTT."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w = cfg.wm_hidden
        self.dt = 1.0 / 50.0
        self.trap_w = cfg.wm_trapezoid_w  # 0.625

        layers: list[nn.Module] = [LinearLNSiLU(cfg.wm_input_dim, w)]
        for _ in range(cfg.wm_layers - 1):
            layers.append(LinearLNSiLU(w, w))
        self.trunk = nn.Sequential(*layers)
        self.delta_head = nn.Linear(w, cfg.wm_state_dim)
        self.done_head = nn.Linear(w, 1)

        nn.init.uniform_(self.delta_head.weight, -1.0e-3, 1.0e-3)
        nn.init.zeros_(self.delta_head.bias)

        # Running input normalizer (380D) and empirical 1-step residual RMS (182D)
        self.register_buffer("in_mean", torch.zeros(cfg.wm_input_dim, dtype=torch.float32))
        self.register_buffer("in_std", torch.ones(cfg.wm_input_dim, dtype=torch.float32))
        self.register_buffer("delta_rms", self._default_residual_floor(cfg.wm_state_dim))
        self.register_buffer("norm_count", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def _default_residual_floor(dim: int) -> torch.Tensor:
        floor = torch.full((dim,), 0.02, dtype=torch.float32)
        floor[0] = 0.01        # root_z (m)
        floor[1:7] = 0.02      # root_rot6d
        floor[7:13] = 0.15     # root lin/ang vel
        floor[13:42] = 0.015   # joint_pos correction (rad)
        floor[42:71] = 0.40    # joint_vel (rad/s)
        floor[71:113] = 0.015  # 14 local body positions (m)
        floor[113:149] = 0.02  # 6 key rot6d
        floor[149:155] = 0.02  # ee_z + mode
        floor[155:182] = 0.02  # s_inter (27D)
        return floor

    @torch.no_grad()
    def update_normalizers(
        self,
        x_wm: torch.Tensor,
        x_wm_next: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
        momentum: float = 0.02,
    ) -> None:
        """Update O(1) input stats and true 1-step residual RMS on clean real transitions."""
        inp = torch.cat([x_wm, a_t, a_prev, m_t, xi], dim=-1).detach().float().reshape(-1, self.cfg.wm_input_dim)
        b_mean = inp.mean(dim=0)
        b_std = inp.std(dim=0, unbiased=False).clamp_min(0.05)

        # Compute exact semi-implicit residual target for joints & root_z, plain delta for other channels
        xf = x_wm.detach().float().reshape(-1, self.cfg.wm_state_dim)
        xnf = x_wm_next.detach().float().reshape(-1, self.cfg.wm_state_dim)
        raw_d = xnf - xf
        qd_eff = self.trap_w * xnf[:, 42:71] + (1.0 - self.trap_w) * xf[:, 42:71]
        raw_d[:, 13:42] = xnf[:, 13:42] - xf[:, 13:42] - self.dt * qd_eff
        vz_eff = self.trap_w * xnf[:, 9:10] + (1.0 - self.trap_w) * xf[:, 9:10]
        raw_d[:, 0:1] = xnf[:, 0:1] - xf[:, 0:1] - self.dt * vz_eff

        floor = self._default_residual_floor(self.cfg.wm_state_dim).to(x_wm.device)
        b_rms = torch.sqrt(raw_d.clamp(-5.0, 5.0).pow(2).mean(dim=0)).clamp_min(floor)

        if self.norm_count.item() == 0:
            self.in_mean.copy_(b_mean)
            self.in_std.copy_(b_std)
            self.delta_rms.copy_(b_rms)
        else:
            self.in_mean.lerp_(b_mean, momentum)
            self.in_std.lerp_(b_std, momentum)
            self.delta_rms.lerp_(b_rms, momentum)
        self.norm_count.add_(1)

    def forward_raw(
        self,
        x_wm: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x_wm, a_t, a_prev, m_t, xi], dim=-1)
        inp_norm = ((inp.float() - self.in_mean) / self.in_std.clamp_min(0.05)).clamp(-8.0, 8.0).to(inp.dtype)
        h = self.trunk(inp_norm)
        # Predict normalized residual bounded smoothly within +-4 RMS (prevents OOD teleportation!)
        u_hat = 4.0 * torch.tanh(self.delta_head(h).float() / 4.0)
        done_logit = self.done_head(h).squeeze(-1)
        return u_hat, done_logit

    def step(
        self,
        x_wm: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
        rho: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Advance 182D local state + optional 4D world anchor rho in fp32 semi-implicit trapezoidal form."""
        u_hat, done_logit = self.forward_raw(x_wm, a_t, a_prev, m_t, xi)

        x_f = x_wm.float()
        d_f = u_hat.float() * self.delta_rms.unsqueeze(0)
        x_next = x_f + d_f

        # Semi-implicit trapezoidal position drift for joint_pos (13:42) and root_z (0)
        qd_cur = x_f[:, 42:71]
        qd_nxt = x_next[:, 42:71]
        qd_eff = self.trap_w * qd_nxt + (1.0 - self.trap_w) * qd_cur
        q_next = x_f[:, 13:42] + self.dt * qd_eff + d_f[:, 13:42]

        vz_eff = self.trap_w * x_next[:, 9:10] + (1.0 - self.trap_w) * x_f[:, 9:10]
        rz_next = x_f[:, 0:1] + self.dt * vz_eff + d_f[:, 0:1]

        # Differentiable Gram-Schmidt orthonormalization on root rot6d (1:7) and 6 key body rot6d (113:149)
        # Prevents off-SO(3) manifold drift during H=16 autoregressive imagination rollouts!
        R_root = rot6d_to_mat(x_next[:, 1:7])
        root_r6 = torch.cat([R_root[:, :, 0], R_root[:, :, 1]], dim=-1)
        R_keys = rot6d_to_mat(x_next[:, 113:149].reshape(-1, 6, 6))
        keys_r6 = torch.cat([R_keys[:, :, :, 0], R_keys[:, :, :, 1]], dim=-1).reshape(-1, 36)

        x_out = torch.cat(
            [rz_next, root_r6, x_next[:, 7:13], q_next, x_next[:, 42:113], keys_r6, x_next[:, 149:]],
            dim=-1,
        )

        rho_next: torch.Tensor | None = None
        if rho is not None:
            rho_f = rho.float()
            vx_eff = self.trap_w * x_next[:, 7] + (1.0 - self.trap_w) * x_f[:, 7]
            vy_eff = self.trap_w * x_next[:, 8] + (1.0 - self.trap_w) * x_f[:, 8]
            wz_eff = self.trap_w * x_next[:, 12] + (1.0 - self.trap_w) * x_f[:, 12]
            c, s = rho_f[:, 2], rho_f[:, 3]
            dx_w = (c * vx_eff - s * vy_eff) * self.dt
            dy_w = (s * vx_eff + c * vy_eff) * self.dt
            dyaw = wz_eff * self.dt
            cd, sd = torch.cos(dyaw), torch.sin(dyaw)
            c_new = c * cd - s * sd
            s_new = s * cd + c * sd
            norm = torch.sqrt((c_new * c_new + s_new * s_new).clamp_min(1.0e-8))
            rho_next = torch.stack([rho_f[:, 0] + dx_w, rho_f[:, 1] + dy_w, c_new / norm, s_new / norm], dim=-1)

        return x_out, done_logit, rho_next

    @staticmethod
    def attach_rho_to_task_187(x_wm_182: torch.Tensor, rho: torch.Tensor | None = None) -> torch.Tensor:
        B = x_wm_182.shape[0]
        zeros_rho = torch.zeros((B, 4), device=x_wm_182.device, dtype=x_wm_182.dtype)
        zeros_bit = torch.zeros((B, 1), device=x_wm_182.device, dtype=x_wm_182.dtype)
        _ = rho
        return torch.cat(
            [
                x_wm_182[:, :149],
                zeros_rho,
                x_wm_182[:, 149:153],
                zeros_bit,
                x_wm_182[:, 153:155],
                x_wm_182[:, 155:182],
            ],
            dim=-1,
        )

    @staticmethod
    def differentiable_mb_reward(x_wm_182: torch.Tensor, x_ref_task_187: torch.Tensor) -> torch.Tensor:
        q_err = (x_wm_182[:, 13:42] - x_ref_task_187[:, 13:42]).pow(2).mean(dim=-1)
        qd_err = (x_wm_182[:, 42:71] - x_ref_task_187[:, 42:71]).pow(2).mean(dim=-1)
        # 3D squared distance per body, mean over 14 bodies (exact match to env compute_mb_reward)
        bp_err = (
            (x_wm_182[:, 71:113] - x_ref_task_187[:, 71:113])
            .reshape(-1, 14, 3)
            .pow(2)
            .sum(dim=-1)
            .mean(dim=-1)
        )
        # Key end-effectors (wrists + ankles) matching env r_ee
        ee_cur = torch.cat(
            [x_wm_182[:, 101:104], x_wm_182[:, 110:113], x_wm_182[:, 80:83], x_wm_182[:, 89:92]], dim=-1
        )
        ee_ref = torch.cat(
            [
                x_ref_task_187[:, 101:104],
                x_ref_task_187[:, 110:113],
                x_ref_task_187[:, 80:83],
                x_ref_task_187[:, 89:92],
            ],
            dim=-1,
        )
        ee_err = (ee_cur - ee_ref).reshape(-1, 4, 3).pow(2).sum(dim=-1).mean(dim=-1)
        # Pelvis + torso rot6d Frobenius squared error (~ so3_log^2) matching env r_rot
        rot_err = (x_wm_182[:, 113:125] - x_ref_task_187[:, 113:125]).pow(2).sum(dim=-1)
        rz_err = (x_wm_182[:, 0] - x_ref_task_187[:, 0]).pow(2)

        R_pel = rot6d_to_mat(x_wm_182[:, 1:7].float())
        upright_cos = R_pel[:, 2, 2].clamp(0.0, 1.0).to(x_wm_182.dtype)
        cur_z = x_wm_182[:, 0]
        ref_z = x_ref_task_187[:, 0]
        h_ratio = (cur_z / ref_z.clamp_min(0.4)).clamp(0.0, 1.1)
        h_drop = torch.relu(ref_z - cur_z)
        h_gate = torch.exp(-12.0 * h_drop.pow(2))

        upright_gate = (0.10 + 0.90 * upright_cos * h_ratio.clamp(0.0, 1.0)) * h_gate
        r_pose = (
            0.26 * torch.exp(-4.0 * q_err)
            + 0.08 * torch.exp(-0.15 * qd_err)
            + 0.22 * torch.exp(-12.0 * bp_err)
            + 0.14 * torch.exp(-16.0 * ee_err)
            + 0.18 * torch.exp(-10.0 * rz_err)
            + 0.16 * torch.exp(-2.0 * rot_err)
        )
        r_track = upright_gate * r_pose + h_gate * (0.12 * upright_cos)
        obj_pres = x_wm_182[:, 173].clamp(0.0, 1.0)
        goal_dist = torch.linalg.vector_norm(x_wm_182[:, 170:173], dim=-1)
        hand_dist = 0.5 * (
            torch.linalg.vector_norm(x_wm_182[:, 176:179], dim=-1)
            + torch.linalg.vector_norm(x_wm_182[:, 179:182], dim=-1)
        )
        r_carry = 0.15 * torch.exp(-3.0 * hand_dist) + 0.20 * torch.exp(-1.5 * goal_dist)
        return r_track + obj_pres * r_carry


class WorldModelEnsemble(nn.Module):
    """Plan A (v10): 2x Independent Semi-Implicit World Model Ensemble for STEVE variance estimation.

    Each member maintains independent weights, normalizers, and Muon optimizer (NO slow EMA).
    Delegates single-model calls (step, update_normalizers, etc.) to member 0 for backward compatibility.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        n_members = max(1, int(cfg.wm_ensemble))
        self.members = nn.ModuleList([SemiImplicitWorldModel(cfg) for _ in range(n_members)])

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def __getitem__(self, idx: int) -> SemiImplicitWorldModel:
        return self.members[idx]  # type: ignore[return-value]

    @property
    def delta_rms(self) -> torch.Tensor:
        return self.members[0].delta_rms  # type: ignore[return-value]

    @torch.no_grad()
    def update_normalizers(
        self,
        x_wm: torch.Tensor,
        x_wm_next: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
        momentum: float = 0.02,
    ) -> None:
        for m in self.members:
            m.update_normalizers(x_wm, x_wm_next, a_t, a_prev, m_t, xi, momentum=momentum)

    def forward_raw(
        self,
        x_wm: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.members[0].forward_raw(x_wm, a_t, a_prev, m_t, xi)

    def step(
        self,
        x_wm: torch.Tensor,
        a_t: torch.Tensor,
        a_prev: torch.Tensor,
        m_t: torch.Tensor,
        xi: torch.Tensor,
        rho: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self.members[0].step(x_wm, a_t, a_prev, m_t, xi, rho=rho)

    @staticmethod
    def attach_rho_to_task_187(x_wm_182: torch.Tensor, rho: torch.Tensor | None = None) -> torch.Tensor:
        return SemiImplicitWorldModel.attach_rho_to_task_187(x_wm_182, rho=rho)

    @staticmethod
    def differentiable_mb_reward(x_wm_182: torch.Tensor, x_ref_task_187: torch.Tensor) -> torch.Tensor:
        return SemiImplicitWorldModel.differentiable_mb_reward(x_wm_182, x_ref_task_187)
