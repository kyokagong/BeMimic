"""M6: Step-0 BFM Successor Predictor S_xi (2x Pessimistic Ensemble, 9.87M / 53.31M)
and M7: Auxiliary Geometry Readout Heads H_zeta^w + H_zeta^rho (0.17M).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bemimic.config.schema import ModelConfig
from bemimic.models.blocks import LinearLNSiLU, PreLNResBlock


class _SuccessorMember(nn.Module):
    """Single dual-stream action-free successor network: [z, h_priv](384) & [z, z_g, tau_cmd](513) -> z_sf(256)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.use_tau_cmd = cfg.use_tau_cmd
        ws = cfg.succ_stream_hidden
        wt = cfg.succ_trunk_hidden
        self.stream1 = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.env_feat_dim, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        s2_in = 2 * cfg.latent_dim + (1 if cfg.use_tau_cmd else 0)
        self.stream2 = nn.Sequential(
            nn.Linear(s2_in, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        assert 2 * ws == wt, "Expected succ_trunk_hidden == 2 * succ_stream_hidden"
        self.blocks = nn.ModuleList([PreLNResBlock(wt, act="mish") for _ in range(cfg.succ_blocks)])
        self.out_ln = nn.LayerNorm(wt)
        self.out_proj = nn.Linear(wt, cfg.latent_dim)

    def forward(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h1 = self.stream1(torch.cat([z, h_priv], dim=-1))
        if self.use_tau_cmd:
            if tau_cmd is None:
                tau_in = torch.full((z.shape[0], 1), 0.01, device=z.device, dtype=z.dtype)
            else:
                tau_in = tau_cmd.to(z.dtype)
                if tau_in.ndim == 1:
                    tau_in = tau_in.unsqueeze(-1)
            h2 = self.stream2(torch.cat([z, z_g, tau_in], dim=-1))
        else:
            h2 = self.stream2(torch.cat([z, z_g], dim=-1))
        h = torch.cat([h1, h2], dim=-1)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.mish(self.out_ln(h)))


class BFMSuccessorEnsemble(nn.Module):
    """M6: 2-member pessimistic BFM successor engine driving long-horizon recovery & navigation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.members = nn.ModuleList([_SuccessorMember(cfg) for _ in range(cfg.succ_ensemble)])

    def forward_all(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        return [m(z, h_priv, z_g, tau_cmd) for m in self.members]

    def forward_mean(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outs = self.forward_all(z, h_priv, z_g, tau_cmd)
        return torch.stack(outs, dim=0).mean(dim=0)

    def normalized_potential(
        self,
        z_cur: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
        kappa: float = 0.25,
    ) -> torch.Tensor:
        """Plan C: Strictly bounded BFM potential Phi(s, z_g, tau) in [0, 1] using BeJEPA pessimistic ensemble."""
        outs = self.forward_all(z_cur, h_priv, z_g, tau_cmd)
        d = float(self.cfg.sphere_radius ** 2)
        q1 = (outs[0] * z_g).sum(dim=-1) / d
        q2 = (outs[1] * z_g).sum(dim=-1) / d if len(outs) > 1 else q1
        q_pess = (0.5 * (q1 + q2) - kappa * (q1 - q2).abs()).clamp(-1.0, 1.0)
        return 0.5 * (1.0 + q_pess)

    def pessimistic_q(
        self,
        z_cur: torch.Tensor,
        z_next: torch.Tensor,
        h_priv_next: torch.Tensor,
        z_g: torch.Tensor,
        gamma: float,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (1-gamma)-normalized pessimistic inner-product value Q_BFM^-."""
        scale = 1.0 / (self.cfg.sphere_radius ** 2)  # Keep inner product O(1)
        qs = []
        for m in self.members:
            z_sf = (1.0 - gamma) * z_cur + gamma * m(z_next, h_priv_next, z_g, tau_cmd)
            qs.append((z_sf * z_g).sum(dim=-1) * scale)
        return torch.stack(qs, dim=0).min(dim=0).values


class HadamardSuccessorMember(nn.Module):
    """Plan A (v10) M6 member: Hadamard Alignment Successor Psi_xi(z, h_priv, z_g, dz_g, tau_cmd) -> R^d.

    CRITICAL (Theorem 2B): Linear output head with NO coordinate-wise tanh so sum-over-coordinates
    linearity V_Psi = 0.5 * (1 + mean(Psi_xi)) holds identically on the sqrt(d)-hypersphere!
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        ws = cfg.succ_stream_hidden
        wt = cfg.succ_trunk_hidden
        self.stream1 = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.env_feat_dim, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        # Stream 2: [z_t (256), z_g (256), dz_g (256), tau_cmd (1)] = 769D
        self.stream2 = nn.Sequential(
            nn.Linear(3 * cfg.latent_dim + 1, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        assert 2 * ws == wt, "Expected succ_trunk_hidden == 2 * succ_stream_hidden"
        self.blocks = nn.ModuleList([PreLNResBlock(wt, act="mish") for _ in range(cfg.succ_blocks)])
        self.out_ln = nn.LayerNorm(wt)
        self.out_proj = nn.Linear(wt, cfg.latent_dim)

    def forward(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        dz_g: torch.Tensor,
        tau_cmd: torch.Tensor,
    ) -> torch.Tensor:
        tau_in = tau_cmd.to(z.dtype)
        if tau_in.ndim == 1:
            tau_in = tau_in.unsqueeze(-1)
        h1 = self.stream1(torch.cat([z, h_priv], dim=-1))
        h2 = self.stream2(torch.cat([z, z_g, dz_g, tau_in], dim=-1))
        h = torch.cat([h1, h2], dim=-1)
        for blk in self.blocks:
            h = blk(h)
        # Strictly linear readout head (NO tanh!) preserving exact coordinate-mean Bellman identity
        return self.out_proj(self.out_ln(h))


class HadamardAlignmentSuccessor(nn.Module):
    """Plan A (v10) M6: 2x Ensemble of Hadamard Alignment Successor Psi_xi (10.13M / 53.84M).

    - Env 1 moving goal (tau_cmd=0): dz_g = z_{g,t+1} - z_{g,t} -> ZERO braking bias!
    - Env 2 static goal (tau_cmd=1): dz_g = 0 -> 100% equivalent to classic BeJEPA/BFM!
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.members = nn.ModuleList([HadamardSuccessorMember(cfg) for _ in range(cfg.succ_ensemble)])

    def forward_all(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        dz_g: torch.Tensor | None = None,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return stacked ensemble predictions of shape ``[M_psi, B, d]``."""
        if dz_g is None:
            dz_g = torch.zeros_like(z_g)
        if tau_cmd is None:
            tau_cmd = torch.zeros((z.shape[0], 1), device=z.device, dtype=z.dtype)
        return torch.stack([m(z, h_priv, z_g, dz_g, tau_cmd) for m in self.members], dim=0)

    @staticmethod
    def psi_to_value(psi: torch.Tensor) -> torch.Tensor:
        """Exact linear readout V_Psi = 0.5 * (1 + (1/d) * sum_i Psi_i) in [0, 1]."""
        return (0.5 * (1.0 + psi.mean(dim=-1))).clamp(0.0, 1.0)

    def compute_td_loss(
        self,
        target_net: "HadamardAlignmentSuccessor",
        z_t: torch.Tensor,
        h_priv_t: torch.Tensor,
        z_g_t: torch.Tensor,
        dz_g_t: torch.Tensor,
        tau_cmd: torch.Tensor,
        z_next: torch.Tensor,
        h_priv_next: torch.Tensor,
        z_g_next: torch.Tensor,
        dz_g_next: torch.Tensor,
        gamma: float = 0.98,
        not_done: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """256D dense vector Hadamard Bellman TD loss with pessimistic scalar argmin selection."""
        pred = self.forward_all(z_t, h_priv_t, z_g_t, dz_g_t, tau_cmd)  # [2, B, d]
        with torch.no_grad():
            psi_next_all = target_net.forward_all(z_next, h_priv_next, z_g_next, dz_g_next, tau_cmd)
            val_next = self.psi_to_value(psi_next_all)  # [2, B]
            min_idx = val_next.argmin(dim=0)            # [B]
            batch_idx = torch.arange(z_t.shape[0], device=z_t.device)
            psi_next_min = psi_next_all[min_idx, batch_idx]  # [B, d]

            gam_t = (
                gamma * not_done.to(z_t.dtype).unsqueeze(-1)
                if not_done is not None
                else torch.full((z_t.shape[0], 1), gamma, device=z_t.device, dtype=z_t.dtype)
            )
            hadamard_now = z_t.detach() * z_g_t.detach()
            td_target = (1.0 - gam_t) * hadamard_now + gam_t * psi_next_min

        loss = sum(F.mse_loss(pred[c], td_target) for c in range(pred.shape[0]))
        return loss / float(pred.shape[0])

    # Backward-compatible helpers for diagnostic scripts
    def normalized_potential(
        self,
        z_cur: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
        dz_g: torch.Tensor | None = None,
        kappa: float = 0.25,
    ) -> torch.Tensor:
        psi_all = self.forward_all(z_cur, h_priv, z_g, dz_g=dz_g, tau_cmd=tau_cmd)
        v_all = self.psi_to_value(psi_all)  # [2, B]
        if v_all.shape[0] > 1:
            return (0.5 * (v_all[0] + v_all[1]) - kappa * (v_all[0] - v_all[1]).abs()).clamp(0.0, 1.0)
        return v_all[0]

    def pessimistic_q(
        self,
        z_cur: torch.Tensor,
        z_next: torch.Tensor,
        h_priv_next: torch.Tensor,
        z_g: torch.Tensor,
        gamma: float,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r_now = ((z_cur * z_g).sum(dim=-1) / float(self.cfg.sphere_radius ** 2)).clamp(0.0, 1.0)
        v_nxt = self.psi_to_value(self.forward_all(z_next, h_priv_next, z_g, tau_cmd=tau_cmd)).min(dim=0).values
        return (1.0 - gamma) * r_now + gamma * v_nxt


class ActionHadamardQMember(nn.Module):
    """Plan A-Turbo (v10.5) M6 member: Action-Conditioned Hadamard Q-Successor Q_Psi(z, h_priv, a, z_g, dz_g, tau) -> R^d.

    Predicts the survival-exact probability alignment vector Phi in R^d whose coordinate mean equals
    Q_Psi = mean(Phi) = E[(1-gamma) sum_k gamma^k (prod_{i<k} c_i) r*(s_{k+1}, g_{k+1})] in [0, 1].
    Linear readout head (NO tanh) initialized with bias=+0.5 so Q starts centered in [0, 1] and
    survival termination c_k = 0 drives future return to exact 0.0 (not 0.5!).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        ws = cfg.succ_stream_hidden
        wt = cfg.succ_trunk_hidden
        # Stream 1: [z_t (256), h_priv (128), a_t (29)] = 413D
        self.stream1 = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.env_feat_dim + cfg.num_joints, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        # Stream 2: [z_t (256), z_g (256), dz_g (256), tau_cmd (1)] = 769D
        self.stream2 = nn.Sequential(
            nn.Linear(3 * cfg.latent_dim + 1, ws),
            nn.LayerNorm(ws),
            nn.Mish(),
        )
        assert 2 * ws == wt, "Expected succ_trunk_hidden == 2 * succ_stream_hidden"
        self.blocks = nn.ModuleList([PreLNResBlock(wt, act="mish") for _ in range(cfg.succ_blocks)])
        self.out_ln = nn.LayerNorm(wt)
        self.out_proj = nn.Linear(wt, cfg.latent_dim)
        nn.init.constant_(self.out_proj.bias, 0.5)

    def forward(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        a_t: torch.Tensor,
        z_g: torch.Tensor,
        dz_g: torch.Tensor,
        tau_cmd: torch.Tensor,
    ) -> torch.Tensor:
        tau_in = tau_cmd.to(z.dtype)
        if tau_in.ndim == 1:
            tau_in = tau_in.unsqueeze(-1)
        h1 = self.stream1(torch.cat([z, h_priv, a_t.to(z.dtype)], dim=-1))
        h2 = self.stream2(torch.cat([z, z_g, dz_g, tau_in], dim=-1))
        h = torch.cat([h1, h2], dim=-1)
        for blk in self.blocks:
            h = blk(h)
        # Strictly linear head (NO tanh) preserving exact coordinate-mean Bellman identity
        return self.out_proj(self.out_ln(h))


class ActionConditionedHadamardQSuccessor(nn.Module):
    """Plan A-Turbo (v10.5) M6: 2x Ensemble of Action-Conditioned Hadamard Q-Successor Q_Psi.

    - Supports true h=0 model-free Q_Psi(s_0, a_0, g_0) gradient on real replay states (0 WM steps)
    - Supports n=8-step Hadamard TD(lambda) with exact soft-survival c_k (Env 1 fall -> 0.0, Env 2 -> 1.0)
    - Coordinate mean psi_to_q(phi) = mean(phi).clamp(0, 1) matches spherical_reward r* in [0, 1] identically!
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.members = nn.ModuleList([ActionHadamardQMember(cfg) for _ in range(cfg.succ_ensemble)])

    def forward_all(
        self,
        z: torch.Tensor,
        h_priv: torch.Tensor,
        a_t: torch.Tensor,
        z_g: torch.Tensor,
        dz_g: torch.Tensor | None = None,
        tau_cmd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return stacked ensemble predictions of shape ``[M_psi, B, d]``."""
        if dz_g is None:
            dz_g = torch.zeros_like(z_g)
        if tau_cmd is None:
            tau_cmd = torch.zeros((z.shape[0], 1), device=z.device, dtype=z.dtype)
        return torch.stack([m(z, h_priv, a_t, z_g, dz_g, tau_cmd) for m in self.members], dim=0)

    @staticmethod
    def psi_to_q(psi: torch.Tensor) -> torch.Tensor:
        """Exact linear readout Q_Psi = (1/d) * sum_i Phi_i in [0, 1]."""
        return psi.mean(dim=-1).clamp(0.0, 1.0)

    @staticmethod
    def psi_to_value(psi: torch.Tensor) -> torch.Tensor:
        """Alias of psi_to_q for interface compatibility with HadamardAlignmentSuccessor."""
        return psi.mean(dim=-1).clamp(0.0, 1.0)

    def compute_nstep_td_loss(
        self,
        target_net: "ActionConditionedHadamardQSuccessor",
        z_seq: torch.Tensor,
        h_priv_0: torch.Tensor,
        h_priv_next_seq: torch.Tensor,
        a_0: torch.Tensor,
        a_next_seq: torch.Tensor,
        z_g_seq: torch.Tensor,
        dz_g_seq: torch.Tensor,
        tau_cmd: torch.Tensor,
        surv_seq: torch.Tensor,
        gamma: float = 0.96,
        td_lam: float = 0.95,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Dense 256D n-step Hadamard TD(lambda) loss over K-step clean windows.

        Args:
            z_seq: ``[B, K+1, d]`` (``z_0 .. z_K``, strictly detached from M2).
            h_priv_0: ``[B, 128]`` live M5 privileged feature at step 0 (carries M5 grad).
            h_priv_next_seq: ``[B, K, 128]`` detached M5 features for steps ``1 .. K``.
            a_0: ``[B, 29]`` executed action at step 0.
            a_next_seq: ``[B, K, 29]`` target actions at steps ``1 .. K`` (noisy pi_ema at K, smoothed replay/pi at 1..K-1).
            z_g_seq: ``[B, K+1, d]`` goal embeddings for steps ``0 .. K`` (``z_g_seq[:, k+1]`` aligns with ``z_seq[:, k+1]``).
            dz_g_seq: ``[B, K+1, d]`` moving-goal velocities (0 on Env 2).
            tau_cmd: ``[B, 1]`` in ``{0.0, 1.0}``.
            surv_seq: ``[B, K]`` survival indicators ``c_0 .. c_{K-1}`` in ``[0, 1]``.
        """
        B, Kp1, d = z_seq.shape
        K = Kp1 - 1
        pred = self.forward_all(
            z_seq[:, 0], h_priv_0, a_0, z_g_seq[:, 0], dz_g_seq[:, 0], tau_cmd
        )  # [2, B, d]

        with torch.no_grad():
            # Evaluate pessimistic target Q_Psi_bar at all K future states (vectorized in 1 batch of B*K!)
            tau_rep = tau_cmd.unsqueeze(1).expand(B, K, 1).reshape(B * K, 1)
            psi_nxt_all = target_net.forward_all(
                z_seq[:, 1:].reshape(B * K, d),
                h_priv_next_seq.reshape(B * K, -1),
                a_next_seq.reshape(B * K, -1),
                z_g_seq[:, 1:].reshape(B * K, d),
                dz_g_seq[:, 1:].reshape(B * K, d),
                tau_rep,
            )  # [2, B*K, d]
            q_nxt_all = self.psi_to_q(psi_nxt_all)  # [2, B*K]
            min_idx = q_nxt_all.argmin(dim=0)       # [B*K]
            ar = torch.arange(B * K, device=z_seq.device)
            psi_boot = psi_nxt_all[min_idx, ar].reshape(B, K, d).float()  # [B, K, d]

            # Exact Mercer PSD Hadamard alignment vectors p_{k+1} = z_{k+1} * z_{g,k}
            # Coordinate mean == <z_{k+1}, z_{g,k}> / d == spherical_reward r* in [0, 1]!
            # Survival termination c_k = 0 multiplies future continuation to exact 0.0!
            p_next = z_seq[:, 1:].float() * z_g_seq[:, :-1].float()  # [B, K, d]
            c_seq = surv_seq.float().unsqueeze(-1)  # [B, K, 1]

            # Backward TD(lambda) recursion from k = K-1 down to 0
            g_vec = psi_boot[:, K - 1]  # bootstrap at s_K
            for k in range(K - 1, -1, -1):
                if k == K - 1:
                    cont = g_vec
                else:
                    cont = (1.0 - td_lam) * psi_boot[:, k] + td_lam * g_vec
                g_vec = (1.0 - gamma) * p_next[:, k] + gamma * c_seq[:, k] * cont

            td_target = g_vec.to(pred.dtype)

        loss = sum(F.mse_loss(pred[c], td_target) for c in range(pred.shape[0])) / float(pred.shape[0])
        with torch.no_grad():
            q_pred = self.psi_to_q(pred).mean(dim=0)
            q_tgt = self.psi_to_q(td_target)
            stats = {
                "loss_s": float(loss.item()),
                "plan_a/v_psi_mean": float(q_pred.mean().item()),
                "plan_a/v_psi_std": float(q_pred.std().item()),
                "plan_a/td_tgt_mean": float(q_tgt.mean().item()),
            }
        return loss, stats

    # Backward-compatible helpers for diagnostic scripts
    def normalized_potential(
        self,
        z_cur: torch.Tensor,
        h_priv: torch.Tensor,
        z_g: torch.Tensor,
        tau_cmd: torch.Tensor | None = None,
        dz_g: torch.Tensor | None = None,
        a_t: torch.Tensor | None = None,
        kappa: float = 0.25,
    ) -> torch.Tensor:
        if a_t is None:
            a_t = torch.zeros((z_cur.shape[0], self.cfg.num_joints), device=z_cur.device, dtype=z_cur.dtype)
        psi_all = self.forward_all(z_cur, h_priv, a_t, z_g, dz_g=dz_g, tau_cmd=tau_cmd)
        v_all = self.psi_to_q(psi_all)
        if v_all.shape[0] > 1:
            return (0.5 * (v_all[0] + v_all[1]) - kappa * (v_all[0] - v_all[1]).abs()).clamp(0.0, 1.0)
        return v_all[0]

    def pessimistic_q(
        self,
        z_cur: torch.Tensor,
        z_next: torch.Tensor,
        h_priv_next: torch.Tensor,
        z_g: torch.Tensor,
        gamma: float,
        tau_cmd: torch.Tensor | None = None,
        a_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if a_next is None:
            a_next = torch.zeros((z_next.shape[0], self.cfg.num_joints), device=z_next.device, dtype=z_next.dtype)
        r_now = ((z_cur * z_g).sum(dim=-1) / float(self.cfg.sphere_radius ** 2)).clamp(0.0, 1.0)
        v_nxt = self.psi_to_q(self.forward_all(z_next, h_priv_next, a_next, z_g, tau_cmd=tau_cmd)).min(dim=0).values
        return (1.0 - gamma) * r_now + gamma * v_nxt


class GeometryReadoutHeads(nn.Module):
    """M7: Wrist 30D (backprops to E_phi) + Root 4D (sg[z_t] diagnostic monitor)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.wrist_head = nn.Sequential(
            LinearLNSiLU(cfg.latent_dim, 256),
            LinearLNSiLU(256, 256),
            nn.Linear(256, 30),
        )
        self.root_head = nn.Sequential(
            LinearLNSiLU(cfg.latent_dim, 128),
            nn.Linear(128, 4),
        )

    def forward(self, z_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wrist_pred = self.wrist_head(z_t)
        root_pred = self.root_head(z_t.detach())
        return wrist_pred, root_pred
