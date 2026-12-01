"""Typed configuration schema for BeMimic (Unitree G1 29-DoF)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal


@dataclass
class ModelConfig:
    """Architecture widths and tensor contract matching docs/design/index.html."""

    profile: Literal["base", "large"] = "base"

    # Canonical G1 29-DoF dimensions
    num_joints: int = 29
    num_tracked_bodies: int = 14
    proprio_step_dim: int = 99       # (q-q0)29 + qd 29 + omega 3 + g 3 + a_prev 29 + rel6d 6
    proprio_history_len: int = 10    # 10 * 99 = 990
    inter_dim: int = 27              # s^obj (19) + s^con (8)
    err_bypass_dim: int = 32         # wrists/ankles pos(12)+so3(12)+head(3)+bounded_root(4)+global_bit(1)
    lidar_dim: int = 103             # 11x9 height (99) + FAST-LIO root anchor (4)
    height_grid_dim: int = 99        # 11 x 9 terrain scan
    phys_ctx_dim: int = 41           # friction(1)+j_bias(29)+com(3)+wrist_load(2)+pd(1)+obj_phys(5)
    wm_body_state_dim: int = 155     # strictly local SE(2)-invariant body state
    wm_state_dim: int = 182          # 155 + 27
    task_body_dim: int = 160         # terrain-free task body state
    task_ref_dim: int = 187          # 160 + 27
    latent_dim: int = 256
    sphere_radius: float = 16.0      # sqrt(256)
    env_feat_dim: int = 128

    # Depth input contract (8 frames x 18 x 32)
    depth_frames: int = 8
    depth_height: int = 18
    depth_width: int = 32

    # M2 Task Encoder E_phi
    task_hidden: int = 512
    task_blocks: int = 4

    # M3 Actor pi_theta
    actor_branch_hidden: int = 512
    actor_trunk_hidden: int = 1024
    actor_blocks: int = 4
    use_logo: bool = True
    use_gated_ref_skip: bool = True
    use_tau_cmd: bool = True         # Plan C: 1D task-horizon scalar tau_cmd (0.01 tracking vs 1.0 recovery)
    ref_skip_tilt_sigma: float = 0.5  # exp(-e_tilt^2 / 0.25)

    # M4 Semi-implicit World Model (Plan A v10: 2x independent ensemble for STEVE variance)
    wm_hidden: int = 1024
    wm_layers: int = 3
    wm_trapezoid_w: float = 0.625
    wm_ensemble: int = 2

    # M5 Privileged Encoder
    priv_hidden: int = 256

    # M6 BFM / Plan A Hadamard Alignment Successor Psi_xi (2x ensemble)
    succ_stream_hidden: int = 512
    succ_trunk_hidden: int = 1024
    succ_blocks: int = 4
    succ_ensemble: int = 2
    use_hadamard_succ: bool = True        # Plan A v10: stream2=[z, z_g, dz_g, tau_cmd](769D) + linear 256D head
    use_action_hadamard_q: bool = True    # Plan A-Turbo (v10.5): Action-Conditioned Q_Psi(z, h_priv, a_t, z_g, dz_g, tau)

    # M8 CPR Discriminator
    disc_hidden: int = 512
    disc_layers: int = 2

    # M9/M10 Critics (2x ensemble each)
    critic_hidden: int = 512
    critic_blocks: int = 3
    critic_ensemble: int = 2

    @property
    def proprio_hist_dim(self) -> int:
        return self.proprio_step_dim * self.proprio_history_len  # 990

    @property
    def actor_branch1_dim(self) -> int:
        # 990 + 128 + 3 + 27 + 32 = 1180
        return self.proprio_hist_dim + self.env_feat_dim + 3 + self.inter_dim + self.err_bypass_dim

    @property
    def actor_branch2_dim(self) -> int:
        # 99 + 512 + 32 (+ 1 tau_cmd) = 644
        return self.proprio_step_dim + 2 * self.latent_dim + self.err_bypass_dim + (1 if self.use_tau_cmd else 0)

    @property
    def wm_input_dim(self) -> int:
        # 155 + 27 + 58 + 99 + 41 = 380
        return self.wm_state_dim + 2 * self.num_joints + self.height_grid_dim + self.phys_ctx_dim

    @property
    def priv_input_dim(self) -> int:
        # 99 + 3 + 41 = 143
        return self.height_grid_dim + 3 + self.phys_ctx_dim

    @property
    def disc_input_dim(self) -> int:
        # 155 + 27 + 256 = 438
        return self.wm_state_dim + self.latent_dim

    @property
    def critic_input_dim(self) -> int:
        # 155 + 27 + 128 + 29 + 256 (+ 1 tau_cmd) = 596
        return self.wm_state_dim + self.env_feat_dim + self.num_joints + self.latent_dim + (1 if self.use_tau_cmd else 0)


@dataclass
class EnvConfig:
    """MuJoCo-Warp Unitree G1 environment with 3D terrains, boxes, real-time depth, and knockdowns."""

    num_envs: int = 4096
    control_hz: float = 50.0
    sim_substeps: int = 4  # 200 Hz physics
    episode_length_s: float = 6.0
    enable_realtime_depth: bool = True
    depth_update_stride: int = 5  # 10 Hz depth sampling -> ages [35,30,25,20,15,10,5,0] (0.7s)
    depth_invalid_m: float = 2.5
    depth_noise_std_m: float = 0.015
    depth_dropout_prob: float = 0.25

    # Terrains (7-family curriculum + climbable platforms)
    enable_terrains: bool = True
    terrain_curriculum: bool = True
    terrain_max_step_h: float = 0.20
    climb_box_min_h: float = 0.20
    climb_box_max_h: float = 0.55

    # Carryable rigid object (s^inter 27D)
    enable_objects: bool = True
    object_task_prob: float = 0.20
    object_mass_range: tuple[float, float] = (1.0, 8.0)
    object_friction_range: tuple[float, float] = (0.4, 1.0)
    object_size_range: tuple[float, float] = (0.22, 0.38)

    # Fall recovery & robustness (I-BFM mechanism)
    disable_fall_termination: bool = True
    lying_init_prob: float = 0.25
    env2_lying_prob: float = 0.50       # Random supine/prone ground-lying init prob inside recovery bucket
    recovery_goal_only_prob: float = 0.50  # Stage 2A dual-track: 50% tau=1 static goal + 50% tau=0 real getup tracking!
    use_frame_bin_rsi: bool = True      # True SuperMimic 5-height-bin adaptive RSI for recovery getup waves
    carry_spawn_clearance_m: float = 0.08  # Surface clearance from G1 bodies to carry box at spawn (prevents t=0.8s trip)
    knockdown_enabled: bool = True
    knockdown_start_iter: int = 5000
    knockdown_force_n: float = 2000.0
    knockdown_duration_s: float = 0.06  # 2000N x 0.06s = 120 N*s (~3.4 m/s impulse on 35 kg G1)
    knockdown_prob_per_s: float = 0.08
    action_lag_range: tuple[int, int] = (1, 4)  # 5..20 ms (substeps)
    wrist_load_range_kg: tuple[float, float] = (0.0, 2.0)

    # Contact budget (headroom for 3D terrains + carryable box + 25% lying init)
    nconmax_per_env: int = 160
    njmax_per_env: int = 2560


@dataclass
class DataConfig:
    """Dataset root and skill mixing ratios."""

    dataset_root: str = "/data/kk/BeMimic/runs/data_g1_v1"
    base_manifest_path: str = "/data/kk/wammimic/runs/mimic-official-recovery-training-20261122/data/manifest.json"
    base_windows_path: str = "/data/kk/wammimic/runs/mimic-official-recovery-training-20261122/data/windows.json"
    raw_data_root: str = "/data/kk/data"
    single_frame_goal_prob: float = 0.50
    mirror_prob: float = 0.0  # Disabled: partial-channel mirroring corrupted body_pos/rot6d parity in M4!
    skill_weights: dict[str, float] = field(
        default_factory=lambda: {
            "loco_dance": 0.30,
            "flip": 0.15,
            "climb": 0.20,
            "carry": 0.15,
            "recovery": 0.20,
        }
    )


@dataclass
class OptimConfig:
    """Muon + FlatAdam + low-LR AdamW routing and three-way EMA."""

    use_muon: bool = True
    muon_lr: float = 2.5e-4
    muon_lr_end: float = 4.0e-5
    wm_lr: float = 4.0e-4
    wm_lr_end: float = 5.0e-5
    lr_hold_frac: float = 0.60       # Hold peak LR steady for first 60% of iters before cosine anneal
    muon_wd: float = 0.1
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5

    task_lr_stage0: float = 3.0e-5   # Faster M2 metric pre-alignment during Stage-0 frozen-Actor warmup
    task_lr_start: float = 1.0e-5
    task_lr_end: float = 1.0e-7
    flat_adam_lr: float = 3.0e-4
    flat_adam_lr_end: float = 3.0e-5
    perc_lr: float = 3.0e-4
    perc_lr_end: float = 3.0e-5

    actor_ema_decay: float = 0.995
    target_ema_decay: float = 0.995
    target_ema_decay_early: float = 0.98  # Plan A-Turbo: faster early M6 target tracking before switch_iter
    target_ema_switch_iter: int = 1500
    perc_ema_decay: float = 0.99
    # World model M4 MUST NOT use slow EMA; use wm_guard instead.
    wm_guard_mult: float = 5.0
    v_guard_mult: float = 5.0
    v_clip_raw: bool = True
    grad_clip_norm: float = 1.0
    grad_clip_elem: float = 0.1


@dataclass
class TrainConfig:
    """Single-loop zero-start training hyperparameters."""

    run_dir: str = "/data/kk/BeMimic/runs/bemimic_base_2gpu"
    mode: Literal["single", "pipeline2gpu"] = "pipeline2gpu"
    sim_gpu: int = 0
    train_gpu: int = 1
    seed: int = 42

    total_iters: int = 16000
    collect_horizon: int = 16       # steps collected per env per chunk (1024*16 = 16,384 transitions/chunk)
    updates_per_collect: int = 8    # balanced 2-GPU pipeline: 8 gradient updates on GPU1 per GPU0 chunk
    replay_capacity: int = 1_000_000
    wm_batch_size: int = 1024
    wm_updates_per_iter: int = 6
    wm_only_iters: int = 300        # Pure WM/Critic/Perc warmup before Actor BPTT starts
    wm_window_k: int = 12
    bfm_batch_size: int = 2048
    actor_batch_size: int = 1024
    perc_batch_size: int = 1024
    perc_updates_per_iter: int = 4
    w_dagger: float = 2.0           # DAgger action-matching loss closing M5 -> M1 perception gap
    actor_m1_mix_prob: float = 0.75 # Fraction of M1 (vs M5) features fed into Actor BPTT
    expl_std_start: float = 0.25
    expl_std_end: float = 0.05

    # Step-0 full-horizon fusion + terminal V(s_H) GAE bootstrap
    horizon_start: int = 4
    horizon_end: int = 16
    warmup_iters: int = 400
    gamma: float = 0.98
    bfm_lam: float = 0.80           # lambda * L_f < 1 prevents OOD compounding error
    alpha_mb: float = 1.0
    alpha_bfm_start: float = 0.0    # Stage-1: Model-Based dominant (0.0); Stage-2: gentle 0.05 -> 0.15
    alpha_bfm_end: float = 0.0
    bfm_rms_min_std: float = 1.0    # Never amplify tiny converged BFM variance (was 0.05 -> 20x noise!)
    use_soft_termination: bool = True
    w_smooth: float = 0.010         # Gentle smoothness preventing chatter without suppressing dynamics
    w_upright_res: float = 0.0      # Removed anti-aligned upright residual penalty
    # Plan A / Plan A-Turbo (v10.5-safe): C1 Sobolev M2 + 2x WM + n=8 Action-Hadamard Q_Psi + Strided 6-Anchor STEVE
    use_plan_a: bool = True
    plan_a_turbo: bool = True
    plan_a_anchors: tuple[int, ...] = (0, 4, 8, 16, 24, 32)
    plan_a_gamma: float = 0.96              # 1 - 0.96^8 = 28% real signal/TD, 1 - 0.96^32 = 73% real r* in H=32
    plan_a_td_n: int = 8                    # n-step Hadamard TD(lambda) on clean k=8 windows
    plan_a_td_lam: float = 0.95
    plan_a_td_action_noise: float = 0.10    # TD3 target smoothing noise clip(N(0, 0.10), +-0.25)
    plan_a_detach_imagined_q_action: bool = True   # Safety Patch #1: live a_0 only at h=0; a_h.detach() at h>=4!
    plan_a_adaptive_var_eps: bool = True           # Safety Patch #3: detached var_eps = 1e-7 + 0.05 * median(var_j)
    plan_a_grad_ckpt_stride: int = 4               # Safety Patch #5: gradient checkpoint every 4 steps for H=32 VRAM
    plan_a_m2_pretrained_path: str = ""            # Phase-0 offline C1 Sobolev M2 checkpoint
    plan_a_m2_freeze_online: bool = True           # Freeze Sobolev M2 during RL so r* is 100% stationary
    plan_a_use_return_reset: bool = True           # SuperMimic Return-Based Reset Sampler for Env 1
    plan_a_wm_hard_contact_ratio: float = 0.30     # Oversample lying/carry contact windows inside M4 WM updates
    plan_a_w_metric: float = 5.0
    plan_a_w_sobolev: float = 1.0
    plan_a_w_uniform: float = 0.005
    plan_a_w_wrist: float = 0.50
    plan_a_w_root: float = 0.05
    plan_a_steve_var_eps: float = 1.0e-4
    plan_a_w_cpr: float = 0.0               # Safety Patch #4: pure Stage-1 single-source STEVE
    plan_a_w_aux: float = 0.0               # Safety Patch #4: zero M10 sitting-collapse hijack
    plan_a_w_smooth: float = 0.003
    plan_a_wm_utd: int = 3                  # Updates per WM member per iter (2 members x 3 = 6 total)
    plan_a_psi_utd: int = 4                 # M5 + M6 n-step Hadamard Q_Psi TD updates per iter
    plan_a_m2_stage0_utd: int = 4           # Extra M2 metric-alignment updates during Stage 0 (if not frozen)
    plan_a_env1_ratio: float = 0.70         # Stratified batch mix: 70% Env 1 tracking + 30% Env 2 recovery
    plan_a_wm_bootstrap_prob: float = 0.85
    plan_a_m1_mix_start_iter: int = 1000
    plan_a_m1_mix_end_iter: int = 2200
    # Plan C (v9): Normalized potential shaping Delta-Phi + Sliding-Goal Bellman + Dual-Env EMA-GradNorm PCGrad
    use_plan_c: bool = False
    plan_c_beta_bfm: float = 1.0
    plan_c_pcgrad_ema_decay: float = 0.99
    plan_c_pcgrad_min_norm: float = 1.0e-3
    plan_c_env1_weight: float = 0.5
    plan_c_env2_weight: float = 0.5
    plan_c_reg_cpr: float = 0.005
    plan_c_reg_aux: float = 0.005
    bfm_mode: Literal["step0", "tail_only", "h1"] = "step0"
    logo_local_weight: float = 4.0 / 7.0
    logo_global_weight: float = 3.0 / 7.0

    # Representation & regularization weights
    lam_d_start: float = 0.1
    lam_d_end: float = 0.001
    lam_orth: float = 1.0e-4
    lam_wrist: float = 0.05
    lam_root: float = 0.05
    w_cpr: float = 0.0              # Stage-1: disabled (eliminates 33x anti-aligned discriminator grad); enable gently in Stage-2
    w_aux: float = 0.0              # Disabled misaligned k=0 off-policy Q_aux term; M10 still provides aligned terminal V(s_H)
    wgan_gp_lambda: float = 10.0
    sil_weight_start: float = 0.25
    sil_decay_iters: int = 400

    # Precision, actor EMA collection switch, logging & checkpoints
    use_bf16: bool = True
    actor_ema_collect_after: int = 1000
    log_every: int = 20
    eval_every: int = 2000
    ckpt_every: int = 2000
    keep_ckpts: int = 5


@dataclass
class EvalConfig:
    """Closed-loop multi-skill evaluation protocol."""

    num_eval_envs: int = 128
    stand_hold_frames: int = 150  # 3.0s @ 50 Hz
    knockdown_force_n: float = 2000.0
    knockdown_duration_s: float = 0.06  # 2000N x 0.06s = 120 N*s (~3.4 m/s impulse on 35 kg G1)
    recovery_window_s: float = 5.0
    flip_min_clearance_m: float = 0.15


@dataclass
class BeMimicConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load_json(cls, path: str | Path) -> "BeMimicConfig":
        raw = json.loads(Path(path).read_text())
        m_dict = dict(raw.get("model", {}))
        t_dict = dict(raw.get("train", {}))
        # Backward compatibility when loading pre-Plan-A / pre-Turbo (v5..v10) checkpoints
        if "wm_ensemble" not in m_dict:
            m_dict["wm_ensemble"] = 1
        if "use_hadamard_succ" not in m_dict:
            m_dict["use_hadamard_succ"] = False
        if "use_action_hadamard_q" not in m_dict:
            m_dict["use_action_hadamard_q"] = False
        if "use_plan_a" not in t_dict:
            t_dict["use_plan_a"] = False
        if "plan_a_turbo" not in t_dict:
            t_dict["plan_a_turbo"] = False
        if "plan_a_anchors" in t_dict and isinstance(t_dict["plan_a_anchors"], list):
            t_dict["plan_a_anchors"] = tuple(int(x) for x in t_dict["plan_a_anchors"])
        return cls(
            model=ModelConfig(**m_dict),
            env=EnvConfig(**raw.get("env", {})),
            data=DataConfig(**raw.get("data", {})),
            optim=OptimConfig(**raw.get("optim", {})),
            train=TrainConfig(**t_dict),
            eval=EvalConfig(**raw.get("eval", {})),
        )
