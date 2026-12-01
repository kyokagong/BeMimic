#!/usr/bin/env python3
"""Main training CLI for BeMimic (Unitree G1 29-DoF, Step-0 real-time depth, 2x RTX 4090)."""

from __future__ import annotations

import argparse
from pathlib import Path

from bemimic.algo.trainer import BeMimicTrainer
from bemimic.config.presets import (
    make_ablation_config,
    make_base_2gpu_config,
    make_base_single_gpu_config,
    make_large_2gpu_config,
    make_smoke_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("base_2gpu", "base_1gpu", "large_2gpu", "smoke", "ablation"),
        default="base_2gpu",
    )
    parser.add_argument(
        "--ablation",
        choices=("tail_only", "h1_bejepa", "no_logo_hard_skip", "lam_1_0", "all_adamw"),
        default=None,
    )
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--collect-horizon", type=int, default=None)
    parser.add_argument("--updates-per-collect", type=int, default=None)
    parser.add_argument("--knockdown-start-iter", type=int, default=None)
    parser.add_argument("--wm-only-iters", type=int, default=None)
    parser.add_argument("--wm-window-k", type=int, default=None)
    parser.add_argument("--w-cpr", type=float, default=None)
    parser.add_argument("--w-aux", type=float, default=None)
    parser.add_argument("--w-dagger", type=float, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--muon-lr-end", type=float, default=None)
    parser.add_argument("--flat-adam-lr", type=float, default=None)
    parser.add_argument("--flat-adam-lr-end", type=float, default=None)
    parser.add_argument("--perc-lr", type=float, default=None)
    parser.add_argument("--perc-lr-end", type=float, default=None)
    parser.add_argument("--horizon-start", type=int, default=None)
    parser.add_argument("--horizon-end", type=int, default=None)
    parser.add_argument("--wm-lr", type=float, default=None)
    parser.add_argument("--wm-lr-end", type=float, default=None)
    parser.add_argument("--plan-a", dest="use_plan_a", action="store_true", default=None)
    parser.add_argument("--no-plan-a", dest="use_plan_a", action="store_false")
    parser.add_argument("--plan-a-turbo", dest="plan_a_turbo", action="store_true", default=None)
    parser.add_argument("--no-plan-a-turbo", dest="plan_a_turbo", action="store_false")
    parser.add_argument("--m2-pretrained", type=str, default=None)
    parser.add_argument("--m2-unfreeze", action="store_true", default=False)
    parser.add_argument("--actor-batch-size", type=int, default=None)
    parser.add_argument("--bfm-batch-size", type=int, default=None)
    parser.add_argument("--plan-a-gamma", type=float, default=None)
    parser.add_argument("--plan-a-td-n", type=int, default=None)
    parser.add_argument("--plan-a-grad-ckpt-stride", type=int, default=None)
    parser.add_argument("--no-return-reset", action="store_true", default=False)
    parser.add_argument("--recovery-goal-only-prob", type=float, default=None)
    parser.add_argument("--wm-hard-contact-ratio", type=float, default=None)
    parser.add_argument("--carry-clearance", type=float, default=None)
    parser.add_argument("--skill-weights", type=str, default=None, help="e.g. loco_dance=0.20,flip=0.15,climb=0.15,carry=0.20,recovery=0.30")
    parser.add_argument("--plan-a-env1-ratio", type=float, default=None)
    parser.add_argument("--plan-a-wm-utd", type=int, default=None)
    parser.add_argument("--plan-a-psi-utd", type=int, default=None)
    parser.add_argument("--plan-a-w-aux", type=float, default=None)
    parser.add_argument("--plan-a-w-cpr", type=float, default=None)
    parser.add_argument("--plan-a-w-smooth", type=float, default=None)
    parser.add_argument("--alpha-bfm-start", type=float, default=None)
    parser.add_argument("--alpha-bfm-end", type=float, default=None)
    parser.add_argument("--w-smooth", type=float, default=None)
    parser.add_argument("--w-upright-res", type=float, default=None)
    parser.add_argument("--plan-c", dest="use_plan_c", action="store_true", default=None)
    parser.add_argument("--no-plan-c", dest="use_plan_c", action="store_false")
    parser.add_argument("--beta-bfm", type=float, default=None)
    parser.add_argument("--env2-lying-prob", type=float, default=None)
    parser.add_argument("--sil-weight-start", type=float, default=None)
    parser.add_argument("--actor-ema-collect-after", type=int, default=None)
    parser.add_argument("--expl-std-start", type=float, default=None)
    parser.add_argument("--expl-std-end", type=float, default=None)
    parser.add_argument("--ckpt-every", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--warm-start", type=Path, default=None)
    args = parser.parse_args()

    if args.preset == "base_2gpu":
        cfg = make_base_2gpu_config(run_dir=args.run_dir)
    elif args.preset == "base_1gpu":
        cfg = make_base_single_gpu_config(run_dir=args.run_dir)
    elif args.preset == "large_2gpu":
        cfg = make_large_2gpu_config(run_dir=args.run_dir)
    elif args.preset == "smoke":
        cfg = make_smoke_config(run_dir=args.run_dir)
    else:
        assert args.ablation is not None, "--ablation is required when --preset ablation"
        cfg = make_ablation_config(args.ablation, run_dir=args.run_dir)

    cfg.train.seed = args.seed
    if args.iters is not None:
        cfg.train.total_iters = args.iters
    if args.num_envs is not None:
        cfg.env.num_envs = args.num_envs
    if args.collect_horizon is not None:
        cfg.train.collect_horizon = args.collect_horizon
    if args.updates_per_collect is not None:
        cfg.train.updates_per_collect = args.updates_per_collect
    if args.knockdown_start_iter is not None:
        cfg.env.knockdown_start_iter = args.knockdown_start_iter
    if args.wm_only_iters is not None:
        cfg.train.wm_only_iters = args.wm_only_iters
    if args.wm_window_k is not None:
        cfg.train.wm_window_k = args.wm_window_k
    if args.w_cpr is not None:
        cfg.train.w_cpr = args.w_cpr
    if args.w_aux is not None:
        cfg.train.w_aux = args.w_aux
    if args.w_dagger is not None:
        cfg.train.w_dagger = args.w_dagger
    if args.muon_lr is not None:
        cfg.optim.muon_lr = args.muon_lr
    if args.muon_lr_end is not None:
        cfg.optim.muon_lr_end = args.muon_lr_end
    if args.flat_adam_lr is not None:
        cfg.optim.flat_adam_lr = args.flat_adam_lr
    if args.flat_adam_lr_end is not None:
        cfg.optim.flat_adam_lr_end = args.flat_adam_lr_end
    if args.perc_lr is not None:
        cfg.optim.perc_lr = args.perc_lr
    if args.perc_lr_end is not None:
        cfg.optim.perc_lr_end = args.perc_lr_end
    if args.horizon_start is not None:
        cfg.train.horizon_start = args.horizon_start
    if args.horizon_end is not None:
        cfg.train.horizon_end = args.horizon_end
    if args.wm_lr is not None:
        cfg.optim.wm_lr = args.wm_lr
    if args.wm_lr_end is not None:
        cfg.optim.wm_lr_end = args.wm_lr_end
    if args.use_plan_a is not None:
        cfg.train.use_plan_a = args.use_plan_a
        if args.use_plan_a:
            cfg.train.use_plan_c = False
            cfg.model.wm_ensemble = 2
            cfg.model.use_hadamard_succ = True
    if args.plan_a_turbo is not None:
        cfg.train.plan_a_turbo = args.plan_a_turbo
        cfg.model.use_action_hadamard_q = args.plan_a_turbo
    if args.m2_pretrained is not None:
        cfg.train.plan_a_m2_pretrained_path = args.m2_pretrained
    if args.m2_unfreeze:
        cfg.train.plan_a_m2_freeze_online = False
    if args.actor_batch_size is not None:
        cfg.train.actor_batch_size = args.actor_batch_size
    if args.bfm_batch_size is not None:
        cfg.train.bfm_batch_size = args.bfm_batch_size
    if args.plan_a_gamma is not None:
        cfg.train.plan_a_gamma = args.plan_a_gamma
    if args.plan_a_td_n is not None:
        cfg.train.plan_a_td_n = args.plan_a_td_n
    if args.plan_a_grad_ckpt_stride is not None:
        cfg.train.plan_a_grad_ckpt_stride = args.plan_a_grad_ckpt_stride
    if args.no_return_reset:
        cfg.train.plan_a_use_return_reset = False
    if args.recovery_goal_only_prob is not None:
        cfg.env.recovery_goal_only_prob = args.recovery_goal_only_prob
    if args.wm_hard_contact_ratio is not None:
        cfg.train.plan_a_wm_hard_contact_ratio = args.wm_hard_contact_ratio
    if args.carry_clearance is not None:
        cfg.env.carry_spawn_clearance_m = args.carry_clearance
    if args.skill_weights is not None:
        sw: dict[str, float] = {}
        for tok in args.skill_weights.split(","):
            tok = tok.strip()
            if not tok:
                continue
            k, v = tok.split("=")
            sw[k.strip()] = float(v.strip())
        if sw:
            cfg.data.skill_weights = sw
    if args.plan_a_env1_ratio is not None:
        cfg.train.plan_a_env1_ratio = args.plan_a_env1_ratio
    if args.plan_a_wm_utd is not None:
        cfg.train.plan_a_wm_utd = args.plan_a_wm_utd
    if args.plan_a_psi_utd is not None:
        cfg.train.plan_a_psi_utd = args.plan_a_psi_utd
    if args.plan_a_w_aux is not None:
        cfg.train.plan_a_w_aux = args.plan_a_w_aux
    if args.plan_a_w_cpr is not None:
        cfg.train.plan_a_w_cpr = args.plan_a_w_cpr
    if args.plan_a_w_smooth is not None:
        cfg.train.plan_a_w_smooth = args.plan_a_w_smooth
    if args.alpha_bfm_start is not None:
        cfg.train.alpha_bfm_start = args.alpha_bfm_start
    if args.alpha_bfm_end is not None:
        cfg.train.alpha_bfm_end = args.alpha_bfm_end
    if args.w_smooth is not None:
        cfg.train.w_smooth = args.w_smooth
    if args.w_upright_res is not None:
        cfg.train.w_upright_res = args.w_upright_res
    if args.use_plan_c is not None:
        cfg.train.use_plan_c = args.use_plan_c
    if args.beta_bfm is not None:
        cfg.train.plan_c_beta_bfm = args.beta_bfm
    if args.env2_lying_prob is not None:
        cfg.env.env2_lying_prob = args.env2_lying_prob
    if args.sil_weight_start is not None:
        cfg.train.sil_weight_start = args.sil_weight_start
    if args.actor_ema_collect_after is not None:
        cfg.train.actor_ema_collect_after = args.actor_ema_collect_after
    if args.expl_std_start is not None:
        cfg.train.expl_std_start = args.expl_std_start
    if args.expl_std_end is not None:
        cfg.train.expl_std_end = args.expl_std_end
    if args.ckpt_every is not None:
        cfg.train.ckpt_every = args.ckpt_every
    if args.log_every is not None:
        cfg.train.log_every = args.log_every

    trainer = BeMimicTrainer(cfg)
    if args.resume is not None and args.warm_start is not None:
        raise ValueError("Specify at most one of --resume or --warm-start")
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} at step {trainer.step_idx}", flush=True)
    elif args.warm_start is not None:
        ws_info = trainer.warm_start_checkpoint(args.warm_start)
        print(
            f"Warm-started from {args.warm_start} "
            f"(source step={ws_info['source_step']}, env_steps={ws_info['source_env_steps']/1e6:.2f}M; "
            f"promoted peak EMA -> live system, fresh LR schedule)",
            flush=True,
        )

    rep = trainer.system.parameter_report()
    print(
        f"BeMimic ready | mode={'pipeline2gpu' if trainer.is_pipeline else 'single'} "
        f"| sim={trainer.sim_device} train={trainer.train_device} "
        f"| envs={cfg.env.num_envs} | train_params={rep['train_total']/1e6:.2f}M "
        f"| deploy_params={rep['deploy_total']/1e6:.2f}M | ema_params={trainer.ema.parameter_count()/1e6:.2f}M",
        flush=True,
    )
    trainer.train()


if __name__ == "__main__":
    main()
