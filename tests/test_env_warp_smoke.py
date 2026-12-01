"""GPU integration smoke test for MuJoCo-Warp G1 env (terrains + carry box + real-time 8x18x32 depth + 2000N push)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bemimic.config.presets import make_smoke_config
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_warp_env import G1WarpEnv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU + MuJoCo-Warp container")
def test_g1_warp_env_step0_depth_and_knockdown() -> None:
    cfg = make_smoke_config(num_envs=16)
    manifest = Path(cfg.data.dataset_root) / "manifest.json"
    if not manifest.exists():
        pytest.skip("Dataset manifest not prepared yet")

    bank = G1MotionBank(manifest, split="train", device="cuda:0")
    env = G1WarpEnv(cfg, bank, device="cuda:0", num_envs=16)
    obs = env.get_observations()
    assert obs["depth_8f"].shape == (16, 8, 18, 32)
    assert obs["o_hist"].shape == (16, 990)
    assert obs["s_inter"].shape == (16, 27)
    assert obs["x_wm"].shape == (16, 182)
    assert obs["x_task"].shape == (16, 187)

    # Trigger 2000N knockdown on first 4 envs and verify impact_break flag fires
    env.trigger_knockdown(torch.arange(4, device="cuda:0"), force_n=2000.0)
    next_obs, r_mb, done, info = env.step(torch.zeros((16, 29), device="cuda:0"))
    assert torch.isfinite(r_mb).all()
    assert torch.isfinite(next_obs["x_wm"]).all()
    assert (info["impact_break"][:4] > 0.5).all()
    # Real-time depth must actually hit ground/terrain (< 1.0 normalized on at least some rays)
    assert float(next_obs["depth_8f"].min().item()) < 0.95
