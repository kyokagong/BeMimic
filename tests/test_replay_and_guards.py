"""Tests for GPU replay buffer impact_break exclusion, 8-frame uint8 depth reconstruction, and guards."""

from __future__ import annotations

import torch

from bemimic.algo.replay import GPUReplayBuffer
from bemimic.config.presets import make_smoke_config
from bemimic.utils.running_stats import ScalarGuardEMA


def test_replay_impact_break_exclusion_and_depth_stack() -> None:
    cfg = make_smoke_config(num_envs=8)
    cfg.train.replay_capacity = 800
    dev = torch.device("cpu")
    buf = GPUReplayBuffer(cfg, num_envs=8, device=dev)
    m = cfg.model

    def fake_obs(step_val: int) -> dict[str, torch.Tensor]:
        return {
            "x_wm": torch.full((8, m.wm_state_dim), float(step_val)),
            "x_task": torch.zeros(8, m.task_ref_dim),
            "x_ref_loc": torch.zeros(8, m.task_ref_dim),
            "x_ref_goal": torch.zeros(8, m.task_ref_dim),
            "o_t": torch.zeros(8, m.proprio_step_dim),
            "o_hist": torch.zeros(8, m.proprio_hist_dim),
            "e_err": torch.zeros(8, m.err_bypass_dim),
            "e_tilt": torch.zeros(8),
            "q_ref_skip": torch.zeros(8, m.num_joints),
            "m_t": torch.zeros(8, m.height_grid_dim),
            "lidar": torch.zeros(8, m.lidar_dim),
            "v_sim": torch.zeros(8, 3),
            "xi": torch.zeros(8, m.phys_ctx_dim),
            "wrist_30": torch.zeros(8, 30),
            "rho": torch.zeros(8, 4),
            "depth_u8": torch.full((8, m.depth_height, m.depth_width), step_val % 256, dtype=torch.uint8),
        }

    # Push 60 steps; inject impact_break at t=25 for ALL envs
    for t in range(60):
        brk = torch.ones(8) if t == 25 else torch.zeros(8)
        buf.push_step(
            obs=fake_obs(t),
            action=torch.zeros(8, 29),
            prev_action=torch.zeros(8, 29),
            next_obs=fake_obs(t + 1),
            r_mb=torch.ones(8),
            r_aux=torch.zeros(8),
            extreme_done=torch.zeros(8),
            impact_break=brk,
        )

    # Sample k=8 clean windows: NONE should contain step 25!
    win = buf.sample_clean_windows(batch_size=32, k=8, mirror_prob=0.0)
    vals = win["x_wm"][:, :, 0]  # [32, 8]
    assert not (vals == 25.0).any(), "Clean WM window leaked an impact_break knockdown frame!"

    # Sample perception batch: 8-frame uint8 depth stack must have exact shape [16, 8, 18, 32]
    pb = buf.sample_perception_batch(16)
    assert pb["depth_8f"].shape == (16, 8, 18, 32)
    assert pb["depth_8f"].min() >= 0.0 and pb["depth_8f"].max() <= 1.0


def test_scalar_guard_skips_spike_and_nan() -> None:
    guard = ScalarGuardEMA(decay=0.9, mult=5.0, warmup_steps=5)
    for _ in range(10):
        assert guard.check_and_update(torch.tensor(1.0)).item() == 1.0
    # 10x spike must be rejected
    assert guard.check_and_update(torch.tensor(10.0)).item() == 0.0
    # NaN must be rejected
    assert guard.check_and_update(torch.tensor(float("nan"))).item() == 0.0
    assert int(guard.skipped.item()) == 2
