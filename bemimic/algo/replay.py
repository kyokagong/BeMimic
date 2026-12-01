"""GPU Ring Replay Buffer with uint8 single-frame depth reconstruction, impact-break masking,
and 50% sagittal physical mirroring for Unitree G1.
"""

from __future__ import annotations

import torch

from bemimic.config.schema import BeMimicConfig
from bemimic.utils.math3d import mirror_g1_joints


class GPUReplayBuffer:
    """Stores rolled-out `(T_ring, num_envs)` transitions on the training GPU.

    Key design features:
      - Stores only 1 uint8 ``18x32`` depth frame per step (576 B/step); reconstructs the
        8-frame stack at ages ``[35,30,25,20,15,10,5,0]`` on the fly during M1 distillation.
      - Tracks ``impact_break`` (2000N knockdown / episode reset boundary) so ``sample_clean_windows(k=8)``
        NEVER feeds discontinuous velocity jumps into the M4 world model.
      - Optional 50% sagittal joint mirroring for M4 world model generalization.
    """

    def __init__(self, cfg: BeMimicConfig, num_envs: int, device: torch.device) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.depth_stride = cfg.env.depth_update_stride
        self.depth_frames = cfg.model.depth_frames
        self.max_age = (self.depth_frames - 1) * self.depth_stride  # 35

        # Ring length T_cap so total capacity ~ cfg.train.replay_capacity
        self.T_cap = max(self.max_age + cfg.train.wm_window_k + 64, cfg.train.replay_capacity // max(1, num_envs))
        T, N = self.T_cap, num_envs
        m = cfg.model

        # Store heavy continuous states in bf16 (matches design doc 4.27 GB budget for 4M steps)
        dtype = torch.bfloat16 if (cfg.train.use_bf16 and device.type == "cuda") else torch.float32
        self.dtype = dtype

        self.x_wm = torch.zeros((T, N, m.wm_state_dim), dtype=dtype, device=device)
        self.x_wm_next = torch.zeros((T, N, m.wm_state_dim), dtype=dtype, device=device)
        self.x_task = torch.zeros((T, N, m.task_ref_dim), dtype=dtype, device=device)
        self.x_task_next = torch.zeros((T, N, m.task_ref_dim), dtype=dtype, device=device)
        self.x_ref_loc = torch.zeros((T, N, m.task_ref_dim), dtype=dtype, device=device)
        self.x_ref_goal = torch.zeros((T, N, m.task_ref_dim), dtype=dtype, device=device)

        self.o_t = torch.zeros((T, N, m.proprio_step_dim), dtype=dtype, device=device)
        self.proprio_hist_len = m.proprio_history_len
        self.e_err = torch.zeros((T, N, m.err_bypass_dim), dtype=dtype, device=device)
        self.e_tilt = torch.zeros((T, N), dtype=dtype, device=device)
        self.q_ref_skip = torch.zeros((T, N, m.num_joints), dtype=dtype, device=device)

        self.action = torch.zeros((T, N, m.num_joints), dtype=dtype, device=device)
        self.prev_action = torch.zeros((T, N, m.num_joints), dtype=dtype, device=device)
        self.m_t = torch.zeros((T, N, m.height_grid_dim), dtype=dtype, device=device)
        self.m_next = torch.zeros((T, N, m.height_grid_dim), dtype=dtype, device=device)
        self.lidar = torch.zeros((T, N, m.lidar_dim), dtype=dtype, device=device)
        self.v_sim = torch.zeros((T, N, 3), dtype=dtype, device=device)
        self.v_next = torch.zeros((T, N, 3), dtype=dtype, device=device)
        self.xi = torch.zeros((T, N, m.phys_ctx_dim), dtype=dtype, device=device)
        self.wrist_30 = torch.zeros((T, N, 30), dtype=dtype, device=device)
        self.rho = torch.zeros((T, N, 4), dtype=dtype, device=device)

        self.r_mb = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.r_aux = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.extreme_done = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.fall_done = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.impact_break = torch.ones((T, N), dtype=torch.bool, device=device)
        self.clip_id = torch.zeros((T, N), dtype=torch.int32, device=device)
        self.clip_frame = torch.zeros((T, N), dtype=torch.int32, device=device)
        self.tau_cmd = torch.full((T, N), 0.01, dtype=torch.float32, device=device)

        # Compact single-frame uint8 depth storage
        self.depth_u8 = torch.full((T, N, m.depth_height, m.depth_width), 255, dtype=torch.uint8, device=device)

        self.ptr = 0
        self.size = 0  # number of valid time slots filled (up to T_cap)

    @torch.no_grad()
    def push_step(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor,
        prev_action: torch.Tensor,
        next_obs: dict[str, torch.Tensor],
        r_mb: torch.Tensor,
        r_aux: torch.Tensor,
        extreme_done: torch.Tensor,
        impact_break: torch.Tensor,
    ) -> None:
        t = self.ptr
        dev = self.device
        dt = self.dtype
        self.x_wm[t].copy_(obs["x_wm"].to(dev, dt, non_blocking=True))
        self.x_wm_next[t].copy_(next_obs["x_wm"].to(dev, dt, non_blocking=True))
        self.x_task[t].copy_(obs["x_task"].to(dev, dt, non_blocking=True))
        self.x_task_next[t].copy_(next_obs["x_task"].to(dev, dt, non_blocking=True))
        self.x_ref_loc[t].copy_(obs["x_ref_loc"].to(dev, dt, non_blocking=True))
        self.x_ref_goal[t].copy_(obs["x_ref_goal"].to(dev, dt, non_blocking=True))

        self.o_t[t].copy_(obs["o_t"].to(dev, dt, non_blocking=True))
        self.e_err[t].copy_(obs["e_err"].to(dev, dt, non_blocking=True))
        self.e_tilt[t].copy_(obs["e_tilt"].to(dev, dt, non_blocking=True))
        self.q_ref_skip[t].copy_(obs["q_ref_skip"].to(dev, dt, non_blocking=True))

        self.action[t].copy_(action.to(dev, dt, non_blocking=True))
        self.prev_action[t].copy_(prev_action.to(dev, dt, non_blocking=True))
        self.m_t[t].copy_(obs["m_t"].to(dev, dt, non_blocking=True))
        self.m_next[t].copy_(next_obs["m_t"].to(dev, dt, non_blocking=True))
        self.lidar[t].copy_(obs["lidar"].to(dev, dt, non_blocking=True))
        self.v_sim[t].copy_(obs["v_sim"].to(dev, dt, non_blocking=True))
        self.v_next[t].copy_(next_obs["v_sim"].to(dev, dt, non_blocking=True))
        self.xi[t].copy_(obs["xi"].to(dev, dt, non_blocking=True))
        self.wrist_30[t].copy_(obs["wrist_30"].to(dev, dt, non_blocking=True))
        self.rho[t].copy_(obs["rho"].to(dev, dt, non_blocking=True))

        self.r_mb[t].copy_(r_mb.to(dev, torch.float32, non_blocking=True))
        self.r_aux[t].copy_(r_aux.to(dev, torch.float32, non_blocking=True))
        self.extreme_done[t].copy_(extreme_done.to(dev, torch.float32, non_blocking=True))
        self.fall_done[t].copy_(extreme_done.to(dev, torch.float32, non_blocking=True))
        self.impact_break[t].copy_(impact_break.to(dev, non_blocking=True) > 0.5)
        if "clip_id" in obs:
            self.clip_id[t].copy_(obs["clip_id"].to(dev, torch.int32, non_blocking=True))
            self.clip_frame[t].copy_(obs["clip_frame"].to(dev, torch.int32, non_blocking=True))
        if "tau_cmd" in obs:
            self.tau_cmd[t].copy_(obs["tau_cmd"].to(dev, torch.float32, non_blocking=True))
        self.depth_u8[t].copy_(obs["depth_u8"].to(dev, non_blocking=True))

        self.ptr = (self.ptr + 1) % self.T_cap
        self.size = min(self.size + 1, self.T_cap)

    @torch.no_grad()
    def push_chunk(self, chunk: dict[str, torch.Tensor]) -> None:
        """Push a rolled-out chunk of shape ``(H_collect, N, ...)`` transferred from sim GPU."""
        H_c = chunk["r_mb"].shape[0]
        dev = self.device
        dt = self.dtype
        for k in range(H_c):
            t = self.ptr
            self.x_wm[t].copy_(chunk["x_wm"][k].to(dev, dt, non_blocking=True))
            self.x_wm_next[t].copy_(chunk["x_wm_next"][k].to(dev, dt, non_blocking=True))
            self.x_task[t].copy_(chunk["x_task"][k].to(dev, dt, non_blocking=True))
            self.x_task_next[t].copy_(chunk["x_task_next"][k].to(dev, dt, non_blocking=True))
            self.x_ref_loc[t].copy_(chunk["x_ref_loc"][k].to(dev, dt, non_blocking=True))
            self.x_ref_goal[t].copy_(chunk["x_ref_goal"][k].to(dev, dt, non_blocking=True))
            self.o_t[t].copy_(chunk["o_t"][k].to(dev, dt, non_blocking=True))
            self.e_err[t].copy_(chunk["e_err"][k].to(dev, dt, non_blocking=True))
            self.e_tilt[t].copy_(chunk["e_tilt"][k].to(dev, dt, non_blocking=True))
            self.q_ref_skip[t].copy_(chunk["q_ref_skip"][k].to(dev, dt, non_blocking=True))
            self.action[t].copy_(chunk["action"][k].to(dev, dt, non_blocking=True))
            self.prev_action[t].copy_(chunk["prev_action"][k].to(dev, dt, non_blocking=True))
            self.m_t[t].copy_(chunk["m_t"][k].to(dev, dt, non_blocking=True))
            self.m_next[t].copy_(chunk["m_next"][k].to(dev, dt, non_blocking=True))
            self.lidar[t].copy_(chunk["lidar"][k].to(dev, dt, non_blocking=True))
            self.v_sim[t].copy_(chunk["v_sim"][k].to(dev, dt, non_blocking=True))
            self.v_next[t].copy_(chunk["v_next"][k].to(dev, dt, non_blocking=True))
            self.xi[t].copy_(chunk["xi"][k].to(dev, dt, non_blocking=True))
            self.wrist_30[t].copy_(chunk["wrist_30"][k].to(dev, dt, non_blocking=True))
            self.rho[t].copy_(chunk["rho"][k].to(dev, dt, non_blocking=True))
            self.r_mb[t].copy_(chunk["r_mb"][k].to(dev, torch.float32, non_blocking=True))
            self.r_aux[t].copy_(chunk["r_aux"][k].to(dev, torch.float32, non_blocking=True))
            self.extreme_done[t].copy_(chunk["extreme_done"][k].to(dev, torch.float32, non_blocking=True))
            if "fall_done" in chunk:
                self.fall_done[t].copy_(chunk["fall_done"][k].to(dev, torch.float32, non_blocking=True))
            else:
                self.fall_done[t].copy_(chunk["extreme_done"][k].to(dev, torch.float32, non_blocking=True))
            self.impact_break[t].copy_(chunk["impact_break"][k].to(dev, non_blocking=True) > 0.5)
            if "clip_id" in chunk:
                self.clip_id[t].copy_(chunk["clip_id"][k].to(dev, torch.int32, non_blocking=True))
                self.clip_frame[t].copy_(chunk["clip_frame"][k].to(dev, torch.int32, non_blocking=True))
            if "tau_cmd" in chunk:
                self.tau_cmd[t].copy_(chunk["tau_cmd"][k].to(dev, torch.float32, non_blocking=True))
            self.depth_u8[t].copy_(chunk["depth_u8"][k].to(dev, non_blocking=True))
            self.ptr = (self.ptr + 1) % self.T_cap
            self.size = min(self.size + 1, self.T_cap)

    def _valid_t_indices(self, margin_back: int = 0, margin_fwd: int = 0) -> torch.Tensor:
        """Return valid starting time indices avoiding wrap-around across ``self.ptr``."""
        if self.size < self.T_cap:
            lo = margin_back
            hi = self.size - margin_fwd
            if hi <= lo:
                return torch.arange(0, max(1, self.size), device=self.device)
            return torch.arange(lo, hi, device=self.device)
        # Full ring: oldest is ptr, newest is ptr - 1
        ages = torch.arange(margin_back, self.T_cap - margin_fwd, device=self.device)
        return (self.ptr + ages) % self.T_cap

    def sample_clean_windows(
        self,
        batch_size: int,
        k: int = 8,
        mirror_prob: float = 0.5,
        include_task: bool = False,
        env1_ratio: float | None = None,
        hard_contact_ratio: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Sample ``k``-step autoregressive windows strictly excluding knockdown/reset breaks.

        When ``include_task=True`` (Plan A-Turbo n-step Hadamard Q_Psi TD), also returns the full
        task/goal/velocity/survival sequences and terminal ``o_hist`` for off-policy pi_ema bootstrapping.
        When ``hard_contact_ratio > 0`` (Stage 2A WM focus), oversamples ground-lying (z < 0.45m) and
        carry-object (has_obj > 0.5) windows so M4 learns sharp ground-contact & box dynamics.
        """
        margin_b = self.proprio_hist_len if include_task else 0
        valid_ts = self._valid_t_indices(margin_back=margin_b, margin_fwd=k + (1 if include_task else 0))
        # Oversample to filter out any window containing impact_break (and stratify Env1/Env2 or hard contacts)
        cand = batch_size * (8 if (env1_ratio is not None or hard_contact_ratio > 0.0) else 2)
        t0 = valid_ts[torch.randint(0, len(valid_ts), (cand,), device=self.device)]
        n0 = torch.randint(0, self.num_envs, (cand,), device=self.device)

        offsets = torch.arange(k, device=self.device)[None, :]  # [1, k]
        ts = (t0[:, None] + offsets) % self.T_cap               # [cand, k]
        ns = n0[:, None].expand(-1, k)

        breaks = self.impact_break[ts, ns]                      # [cand, k]
        clean = ~breaks.any(dim=1)
        if env1_ratio is not None and batch_size >= 2:
            n1 = max(1, min(batch_size - 1, int(round(batch_size * env1_ratio))))
            n2 = batch_size - n1
            tau0 = self.tau_cmd[t0, n0]

            def _pick_w(mask: torch.Tensor, count: int) -> torch.Tensor:
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if idx.numel() >= count:
                    return idx[:count]
                if idx.numel() > 0:
                    return idx[torch.randint(0, idx.numel(), (count,), device=self.device)]
                # Fallback to any clean window if one bucket is empty
                c_idx = torch.nonzero(clean, as_tuple=False).squeeze(-1)
                if c_idx.numel() > 0:
                    return c_idx[torch.randint(0, c_idx.numel(), (count,), device=self.device)]
                return torch.arange(count, device=self.device)

            sel = torch.cat([_pick_w(clean & (tau0 < 0.5), n1), _pick_w(clean & (tau0 >= 0.5), n2)], dim=0)
        elif hard_contact_ratio > 0.0 and batch_size >= 4:
            n_hard = max(1, min(batch_size - 1, int(round(batch_size * hard_contact_ratio))))
            n_uni = batch_size - n_hard
            x0_c = self.x_wm[t0, n0]
            # Ground-lying/low-pelvis (z < 0.45m) OR carry-object (s_inter has_obj at index 155+18=173)
            is_hard = (x0_c[:, 0] < 0.45) | (x0_c[:, 173] > 0.5)
            hard_idx = torch.nonzero(clean & is_hard, as_tuple=False).squeeze(-1)
            clean_idx = torch.nonzero(clean, as_tuple=False).squeeze(-1)
            if hard_idx.numel() >= n_hard:
                sel_h = hard_idx[:n_hard]
            elif hard_idx.numel() > 0:
                sel_h = hard_idx[torch.randint(0, hard_idx.numel(), (n_hard,), device=self.device)]
            elif clean_idx.numel() > 0:
                sel_h = clean_idx[torch.randint(0, clean_idx.numel(), (n_hard,), device=self.device)]
            else:
                sel_h = torch.arange(n_hard, device=self.device)
            if clean_idx.numel() >= n_uni:
                sel_u = clean_idx[:n_uni]
            elif clean_idx.numel() > 0:
                sel_u = clean_idx[torch.randint(0, clean_idx.numel(), (n_uni,), device=self.device)]
            else:
                sel_u = torch.arange(n_uni, device=self.device)
            sel = torch.cat([sel_h, sel_u], dim=0)
        else:
            clean_idx = torch.nonzero(clean, as_tuple=False).squeeze(-1)
            if clean_idx.numel() >= batch_size:
                sel = clean_idx[:batch_size]
            elif clean_idx.numel() > 0:
                rep = torch.randint(0, clean_idx.numel(), (batch_size,), device=self.device)
                sel = clean_idx[rep]
            else:
                sel = torch.arange(batch_size, device=self.device)

        ts = ts[sel]  # [B, k]
        ns = ns[sel]  # [B, k]

        x_wm = self.x_wm[ts, ns].float()
        x_wm_next = self.x_wm_next[ts, ns].float()
        a_t = self.action[ts, ns].float()
        a_prev = self.prev_action[ts, ns].float()
        m_t = self.m_t[ts, ns].float()
        xi = self.xi[ts, ns].float()
        done = self.extreme_done[ts, ns].float()

        # 50% physical sagittal mirroring on G1 joints/actions/lateral velocities
        if mirror_prob > 0.0 and not include_task:
            flip = torch.rand((batch_size, 1, 1), device=self.device) < mirror_prob
            if flip.any():
                a_t = torch.where(flip, mirror_g1_joints(a_t), a_t)
                a_prev = torch.where(flip, mirror_g1_joints(a_prev), a_prev)
                # Mirror joint pos (13:42), joint vel (42:71), and lateral root vel/ang (vy=8, wx=10, wz=12)
                x_mir = x_wm.clone()
                xn_mir = x_wm_next.clone()
                for arr in (x_mir, xn_mir):
                    arr[..., 13:42] = mirror_g1_joints(arr[..., 13:42])
                    arr[..., 42:71] = mirror_g1_joints(arr[..., 42:71])
                    arr[..., 8] = -arr[..., 8]
                    arr[..., 10] = -arr[..., 10]
                    arr[..., 12] = -arr[..., 12]
                x_wm = torch.where(flip, x_mir, x_wm)
                x_wm_next = torch.where(flip, xn_mir, x_wm_next)

                # Mirror 11x9 height scan laterally (flip 9-col axis)
                m_mir = m_t.reshape(batch_size, k, 11, 9).flip(-1).reshape(batch_size, k, 99)
                m_t = torch.where(flip, m_mir, m_t)

        out: dict[str, torch.Tensor] = {
            "x_wm": x_wm,
            "x_wm_next": x_wm_next,
            "a_t": a_t,
            "a_prev": a_prev,
            "m_t": m_t,
            "xi": xi,
            "extreme_done": done,
        }
        if include_task:
            t_end = (ts[:, -1] + 1) % self.T_cap
            n_end = ns[:, -1]
            ages = torch.arange(self.proprio_hist_len - 1, -1, -1, device=self.device, dtype=torch.long)
            t_hist_end = (t_end[:, None] - ages[None, :]) % self.T_cap  # [B, 10]
            n_hist_end = n_end[:, None].expand(-1, self.proprio_hist_len)
            out.update(
                {
                    "x_task": self.x_task[ts, ns].float(),
                    "x_task_next": self.x_task_next[ts, ns].float(),
                    "x_ref_loc": self.x_ref_loc[ts, ns].float(),
                    "x_ref_goal": self.x_ref_goal[ts, ns].float(),
                    "m_next": self.m_next[ts, ns].float(),
                    "v_sim": self.v_sim[ts, ns].float(),
                    "v_next": self.v_next[ts, ns].float(),
                    "o_t": self.o_t[ts[:, 0], ns[:, 0]].float(),
                    "fall_done": self.fall_done[ts, ns].float(),
                    "clip_id": self.clip_id[ts, ns].long(),
                    "clip_frame": self.clip_frame[ts, ns].long(),
                    "tau_cmd": self.tau_cmd[ts[:, 0], ns[:, 0]],
                    # Terminal state s_K (at t0 + k) for off-policy TD3 pi_ema(s_K) bootstrap
                    "o_t_end": self.o_t[t_end, n_end].float(),
                    "o_hist_end": self.o_t[t_hist_end, n_hist_end].float().reshape(batch_size, -1),
                    "e_err_end": self.e_err[t_end, n_end].float(),
                    "e_tilt_end": self.e_tilt[t_end, n_end].float(),
                    "q_ref_skip_end": self.q_ref_skip[t_end, n_end].float(),
                    "s_inter_end": self.x_wm[t_end, n_end, 155:182].float(),
                }
            )
        return out

    def _gather_transitions(
        self,
        t_idx: torch.Tensor,
        n_idx: torch.Tensor,
        include_perception: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_size = t_idx.shape[0]
        ages = torch.arange(self.proprio_hist_len - 1, -1, -1, device=self.device, dtype=torch.long)
        t_hist = (t_idx[:, None] - ages[None, :]) % self.T_cap  # [B, 10]
        n_hist = n_idx[:, None].expand(-1, self.proprio_hist_len)
        o_hist = self.o_t[t_hist, n_hist].float().reshape(batch_size, -1)
        out = {
            "x_wm": self.x_wm[t_idx, n_idx].float(),
            "x_wm_next": self.x_wm_next[t_idx, n_idx].float(),
            "x_task": self.x_task[t_idx, n_idx].float(),
            "x_task_next": self.x_task_next[t_idx, n_idx].float(),
            "x_ref_loc": self.x_ref_loc[t_idx, n_idx].float(),
            "x_ref_goal": self.x_ref_goal[t_idx, n_idx].float(),
            "o_t": self.o_t[t_idx, n_idx].float(),
            "o_hist": o_hist,
            "e_err": self.e_err[t_idx, n_idx].float(),
            "e_tilt": self.e_tilt[t_idx, n_idx].float(),
            "q_ref_skip": self.q_ref_skip[t_idx, n_idx].float(),
            "a_t": self.action[t_idx, n_idx].float(),
            "a_prev": self.prev_action[t_idx, n_idx].float(),
            "m_t": self.m_t[t_idx, n_idx].float(),
            "m_next": self.m_next[t_idx, n_idx].float(),
            "v_sim": self.v_sim[t_idx, n_idx].float(),
            "v_next": self.v_next[t_idx, n_idx].float(),
            "xi": self.xi[t_idx, n_idx].float(),
            "wrist_30": self.wrist_30[t_idx, n_idx].float(),
            "rho": self.rho[t_idx, n_idx].float(),
            "r_mb": self.r_mb[t_idx, n_idx],
            "r_aux": self.r_aux[t_idx, n_idx],
            "extreme_done": self.extreme_done[t_idx, n_idx],
            "fall_done": self.fall_done[t_idx, n_idx],
            "clip_id": self.clip_id[t_idx, n_idx].long(),
            "clip_frame": self.clip_frame[t_idx, n_idx].long(),
            "tau_cmd": self.tau_cmd[t_idx, n_idx],
        }
        if include_perception:
            d_ages = torch.tensor(
                [self.max_age - k * self.depth_stride for k in range(self.depth_frames)],
                device=self.device,
                dtype=torch.long,
            )
            t_stack = (t_idx[:, None] - d_ages[None, :]) % self.T_cap
            n_stack = n_idx[:, None].expand(-1, self.depth_frames)
            out["depth_8f"] = self.depth_u8[t_stack, n_stack].float() * (1.0 / 255.0)
            out["lidar"] = self.lidar[t_idx, n_idx].float()
        return out

    def sample_transitions(self, batch_size: int, include_perception: bool = False) -> dict[str, torch.Tensor]:
        """Sample i.i.d. transitions and reconstruct 10-frame o_hist (990D) (+ optional 8f depth) on the fly."""
        margin_b = max(self.proprio_hist_len, self.max_age if include_perception else 0)
        valid_ts = self._valid_t_indices(margin_back=margin_b, margin_fwd=1)
        t_idx = valid_ts[torch.randint(0, len(valid_ts), (batch_size,), device=self.device)]
        n_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        return self._gather_transitions(t_idx, n_idx, include_perception=include_perception)

    def sample_env_transitions(
        self,
        batch_size: int,
        is_recovery_env: bool,
        include_perception: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Plan C: Sample specifically from Env 1 (tau_cmd < 0.5, Tracking) or Env 2 (tau_cmd >= 0.5, Recovery)."""
        margin_b = max(self.proprio_hist_len, self.max_age if include_perception else 0)
        valid_ts = self._valid_t_indices(margin_back=margin_b, margin_fwd=1)
        cand = batch_size * 8
        t_c = valid_ts[torch.randint(0, len(valid_ts), (cand,), device=self.device)]
        n_c = torch.randint(0, self.num_envs, (cand,), device=self.device)
        tau_c = self.tau_cmd[t_c, n_c]
        mask = (tau_c >= 0.5) if is_recovery_env else (tau_c < 0.5)
        match_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if match_idx.numel() >= batch_size:
            sel = match_idx[:batch_size]
            t_idx, n_idx = t_c[sel], n_c[sel]
        elif match_idx.numel() > 0:
            rep = torch.randint(0, match_idx.numel(), (batch_size,), device=self.device)
            sel = match_idx[rep]
            t_idx, n_idx = t_c[sel], n_c[sel]
        else:
            t_idx, n_idx = t_c[:batch_size], n_c[:batch_size]
        return self._gather_transitions(t_idx, n_idx, include_perception=include_perception)

    def sample_stratified(
        self,
        batch_size: int,
        env1_ratio: float = 0.70,
        include_perception: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Plan A: Stratified sampling combining Env 1 (tau < 0.5) and Env 2 (tau >= 0.5) in one batch."""
        n1 = max(1, min(batch_size - 1, int(round(batch_size * env1_ratio)))) if batch_size >= 2 else batch_size
        n2 = batch_size - n1
        margin_b = max(self.proprio_hist_len, self.max_age if include_perception else 0)
        valid_ts = self._valid_t_indices(margin_back=margin_b, margin_fwd=1)
        cand = batch_size * 8
        t_c = valid_ts[torch.randint(0, len(valid_ts), (cand,), device=self.device)]
        n_c = torch.randint(0, self.num_envs, (cand,), device=self.device)
        tau_c = self.tau_cmd[t_c, n_c]

        def _pick(mask: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
            if count <= 0:
                return torch.empty(0, dtype=torch.long, device=self.device), torch.empty(0, dtype=torch.long, device=self.device)
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if idx.numel() >= count:
                sel = idx[:count]
                return t_c[sel], n_c[sel]
            if idx.numel() > 0:
                rep = torch.randint(0, idx.numel(), (count,), device=self.device)
                sel = idx[rep]
                return t_c[sel], n_c[sel]
            return t_c[:count], n_c[:count]

        t1, n1_i = _pick(tau_c < 0.5, n1)
        t2, n2_i = _pick(tau_c >= 0.5, n2)
        t_idx = torch.cat([t1, t2], dim=0)
        n_idx = torch.cat([n1_i, n2_i], dim=0)
        return self._gather_transitions(t_idx, n_idx, include_perception=include_perception)

    def sample_metric_pairs(
        self,
        batch_size: int,
        ratio: tuple[float, float, float] = (0.50, 0.30, 0.20),
    ) -> dict[str, torch.Tensor]:
        """Plan A: Sample (x_a, x_b) contrastive pairs for M2 isometric physical-kernel alignment.

        Recipe (planA.html Section 6.1):
          - 50% near-frame / policy-vs-ref pairs (dt in [1, 8] + (x_task, x_ref_loc))
          - 30% far same-trajectory pairs (dt in [10, 60])
          - 20% cross-trajectory / lying-vs-standing global pairs
        """
        n_near = max(1, int(round(batch_size * ratio[0])))
        n_far = max(1, int(round(batch_size * ratio[1])))
        n_cross = max(0, batch_size - n_near - n_far)

        max_far_dt = min(60, max(12, self.size - 2))
        valid_ts_near = self._valid_t_indices(margin_back=0, margin_fwd=min(9, max(1, self.size - 1)))
        valid_ts_far = self._valid_t_indices(margin_back=0, margin_fwd=min(max_far_dt + 1, max(1, self.size - 1)))
        valid_ts_all = self._valid_t_indices(margin_back=0, margin_fwd=1)

        # 1. Near pairs: half policy-vs-ref (exact tracking distribution), half same-traj dt in [1..8]
        n_ref = n_near // 2
        n_dt = n_near - n_ref
        t_ref = valid_ts_all[torch.randint(0, len(valid_ts_all), (n_ref,), device=self.device)]
        e_ref = torch.randint(0, self.num_envs, (n_ref,), device=self.device)
        xa_ref = self.x_task[t_ref, e_ref].float()
        xb_ref = self.x_ref_loc[t_ref, e_ref].float()

        t_n1 = valid_ts_near[torch.randint(0, len(valid_ts_near), (n_dt,), device=self.device)]
        e_n1 = torch.randint(0, self.num_envs, (n_dt,), device=self.device)
        dt_n = torch.randint(1, min(9, max(2, self.size)), (n_dt,), device=self.device)
        t_n2 = (t_n1 + dt_n) % self.T_cap
        xa_dt = self.x_task[t_n1, e_n1].float()
        xb_dt = self.x_task[t_n2, e_n1].float()

        # 2. Far same-trajectory pairs: dt in [10..60]
        t_f1 = valid_ts_far[torch.randint(0, len(valid_ts_far), (n_far,), device=self.device)]
        e_f1 = torch.randint(0, self.num_envs, (n_far,), device=self.device)
        lo_far = min(10, max(1, max_far_dt - 1))
        dt_f = torch.randint(lo_far, max(lo_far + 1, max_far_dt), (n_far,), device=self.device)
        t_f2 = (t_f1 + dt_f) % self.T_cap
        xa_far = self.x_task[t_f1, e_f1].float()
        xb_far = self.x_task[t_f2, e_f1].float()

        # 3. Cross-trajectory / lying-standing pairs
        t_c1 = valid_ts_all[torch.randint(0, len(valid_ts_all), (n_cross,), device=self.device)]
        e_c1 = torch.randint(0, self.num_envs, (n_cross,), device=self.device)
        t_c2 = valid_ts_all[torch.randint(0, len(valid_ts_all), (n_cross,), device=self.device)]
        e_c2 = torch.randint(0, self.num_envs, (n_cross,), device=self.device)
        xa_cross = self.x_task[t_c1, e_c1].float()
        xb_cross = self.x_task[t_c2, e_c2].float()

        t_all = torch.cat([t_ref, t_n1, t_f1, t_c1], dim=0)
        e_all = torch.cat([e_ref, e_n1, e_f1, e_c1], dim=0)
        return {
            "x_a": torch.cat([xa_ref, xa_dt, xa_far, xa_cross], dim=0),
            "x_b": torch.cat([xb_ref, xb_dt, xb_far, xb_cross], dim=0),
            "wrist_a": self.wrist_30[t_all, e_all].float(),
            "rho_a": self.rho[t_all, e_all].float(),
        }

    def sample_perception_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample transitions and reconstruct 8-frame depth stacks ``[B, 8, 18, 32]`` from uint8 ring."""
        valid_ts = self._valid_t_indices(margin_back=self.max_age, margin_fwd=1)
        t_idx = valid_ts[torch.randint(0, len(valid_ts), (batch_size,), device=self.device)]
        n_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)

        ages = torch.tensor(
            [self.max_age - k * self.depth_stride for k in range(self.depth_frames)],
            device=self.device,
            dtype=torch.long,
        )  # [35, 30, 25, 20, 15, 10, 5, 0]
        t_stack = (t_idx[:, None] - ages[None, :]) % self.T_cap  # [B, 8]
        n_stack = n_idx[:, None].expand(-1, self.depth_frames)
        depth_8f = self.depth_u8[t_stack, n_stack].float() * (1.0 / 255.0)

        return {
            "depth_8f": depth_8f,
            "lidar": self.lidar[t_idx, n_idx].float(),
            "o_t": self.o_t[t_idx, n_idx].float(),
            "s_inter": self.x_wm[t_idx, n_idx, 155:182].float(),
            "m_t": self.m_t[t_idx, n_idx].float(),
            "v_sim": self.v_sim[t_idx, n_idx].float(),
            "xi": self.xi[t_idx, n_idx].float(),
            "x_task": self.x_task[t_idx, n_idx].float(),
        }
