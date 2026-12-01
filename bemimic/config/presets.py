"""Named presets for BeMimic-Base (2x4090), BeMimic-Large, Smoke, and the 4 core ablations."""

from __future__ import annotations

from typing import Literal

from bemimic.config.schema import BeMimicConfig, EnvConfig, ModelConfig, OptimConfig, TrainConfig


def make_base_2gpu_config(run_dir: str = "/data/kk/BeMimic/runs/bemimic_base_2gpu") -> BeMimicConfig:
    """Default 2x RTX 4090 BeMimic-Base preset (GPU0: 4096 envs + depth, GPU1/3: Learner only)."""
    return BeMimicConfig(
        model=ModelConfig(profile="base"),
        env=EnvConfig(num_envs=4096, enable_realtime_depth=True),
        train=TrainConfig(
            run_dir=run_dir,
            mode="pipeline2gpu",
            sim_gpu=0,
            train_gpu=1,
            collect_horizon=16,
            updates_per_collect=6,
        ),
    )


def make_base_single_gpu_config(run_dir: str = "/data/kk/BeMimic/runs/bemimic_base_1gpu") -> BeMimicConfig:
    """Single-GPU fallback preset for debugging or compact ablations."""
    return BeMimicConfig(
        model=ModelConfig(profile="base"),
        env=EnvConfig(num_envs=1024, enable_realtime_depth=True),
        train=TrainConfig(
            run_dir=run_dir,
            mode="single",
            sim_gpu=0,
            train_gpu=0,
            replay_capacity=1_000_000,
        ),
    )


def make_large_2gpu_config(run_dir: str = "/data/kk/BeMimic/runs/bemimic_large_2gpu") -> BeMimicConfig:
    """BeMimic-Large (~123.54M train / ~38.58M deploy) on 2x 4090 --pipeline."""
    return BeMimicConfig(
        model=ModelConfig(
            profile="large",
            task_hidden=1024,
            task_blocks=6,
            actor_branch_hidden=1024,
            actor_trunk_hidden=2048,
            actor_blocks=6,
            wm_hidden=2048,
            wm_layers=3,
            succ_stream_hidden=1024,
            succ_trunk_hidden=2048,
            succ_blocks=6,
            disc_hidden=1024,
            disc_layers=3,
            critic_hidden=1024,
            critic_blocks=4,
        ),
        env=EnvConfig(num_envs=2048, enable_realtime_depth=True),
        train=TrainConfig(
            run_dir=run_dir,
            mode="pipeline2gpu",
            sim_gpu=0,
            train_gpu=1,
            actor_batch_size=512,
        ),
    )


def make_smoke_config(run_dir: str = "/data/kk/BeMimic/runs/smoke_test", num_envs: int = 128) -> BeMimicConfig:
    """Fast end-to-end smoke config validating physics, depth, WM, BFM, LOGO, Muon, and EMA."""
    return BeMimicConfig(
        model=ModelConfig(profile="base"),
        env=EnvConfig(
            num_envs=num_envs,
            enable_realtime_depth=True,
            knockdown_start_iter=20,
        ),
        train=TrainConfig(
            run_dir=run_dir,
            mode="single",
            sim_gpu=0,
            train_gpu=0,
            total_iters=100,
            collect_horizon=16,
            replay_capacity=50_000,
            wm_batch_size=64,
            wm_updates_per_iter=2,
            wm_only_iters=0,
            bfm_batch_size=128,
            actor_batch_size=64,
            perc_batch_size=64,
            warmup_iters=20,
            log_every=10,
            eval_every=50,
            ckpt_every=50,
        ),
    )


AblationName = Literal[
    "tail_only",
    "h1_bejepa",
    "no_logo_hard_skip",
    "lam_1_0",
    "all_adamw",
]


def make_ablation_config(
    name: AblationName,
    run_dir: str,
    total_iters: int = 8000,
) -> BeMimicConfig:
    """Build one of the four mandatory ablation variants from docs/design/index.html."""
    cfg = make_base_2gpu_config(run_dir=run_dir)
    cfg.train.total_iters = total_iters
    if name == "tail_only":
        cfg.train.bfm_mode = "tail_only"
    elif name == "h1_bejepa":
        cfg.train.bfm_mode = "h1"
        cfg.train.horizon_start = 1
        cfg.train.horizon_end = 1
    elif name == "no_logo_hard_skip":
        cfg.model.use_logo = False
        cfg.model.use_gated_ref_skip = False
    elif name == "lam_1_0":
        cfg.train.bfm_lam = 1.0
    elif name == "all_adamw":
        cfg.optim = OptimConfig(use_muon=False)
    else:
        raise ValueError(f"Unknown ablation: {name}")
    return cfg
