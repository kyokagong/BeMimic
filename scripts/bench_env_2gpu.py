#!/usr/bin/env python3
"""Benchmark BeMimic G1 MuJoCo-Warp environment (3D terrains + carry box + real-time 8x18x32 depth)
and 2x RTX 4090 VRAM / throughput headroom.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from bemimic.config.presets import make_base_2gpu_config
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--no-depth", action="store_true")
    args = parser.parse_args()

    cfg = make_base_2gpu_config()
    cfg.env.num_envs = args.num_envs
    cfg.env.enable_realtime_depth = not args.no_depth

    manifest = Path(cfg.data.dataset_root) / "manifest.json"
    bank = G1MotionBank(manifest, split="train", device="cuda:0")
    env = G1WarpEnv(cfg, bank, device="cuda:0", num_envs=args.num_envs)

    # Warmup 8 steps
    zero_act = torch.zeros((args.num_envs, 29), device="cuda:0")
    for _ in range(8):
        env.step(zero_act)
    torch.cuda.synchronize("cuda:0")

    t0 = time.perf_counter()
    for _ in range(args.steps):
        obs, r_mb, done, info = env.step(zero_act)
    torch.cuda.synchronize("cuda:0")
    dt = time.perf_counter() - t0
    fps = (args.num_envs * args.steps) / dt
    sim_vram = torch.cuda.max_memory_allocated("cuda:0") / 1e9

    print(f"[GPU 0 Env Bench] num_envs={args.num_envs} depth={cfg.env.enable_realtime_depth}")
    print(f"  Throughput : {fps:,.0f} env-steps/s ({dt/args.steps*1000:.2f} ms/ctrl-step)")
    print(f"  Peak VRAM  : {sim_vram:.2f} GB / 24.0 GB")
    print(f"  Depth shape: {tuple(obs['depth_8f'].shape)}, min={obs['depth_8f'].min():.3f}, max={obs['depth_8f'].max():.3f}")
    print(f"  s_inter    : {tuple(obs['s_inter'].shape)}, active_obj_envs={int(env.obj_present.sum().item())}")

    # Check parameter parity
    sys_net = BeMimicSystem(cfg.model)
    rep = sys_net.parameter_report()
    print("[Model Params - BeMimic-Base]")
    for k, v in rep.items():
        print(f"  {k:14s}: {v:>10,d} ({v/1e6:.2f} M)")


if __name__ == "__main__":
    main()
