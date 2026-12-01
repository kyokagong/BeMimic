"""GPU-vectorized Unitree G1 (29-DoF) MuJoCo-Warp environment for BeMimic.

Implements the complete design contract from docs/design/index.html:
  - 50 Hz control (4x 200 Hz PD substeps) with randomized action lag (1..4 substeps)
  - 7-family procedural 3D terrains (flat, rough, slope, stairs up/down, climb boxes, hurdles)
  - Dynamic carryable rigid box producing exact 27D ``s^inter`` (zero-padded on pure motion)
  - Real-time Step-0 ``8x18x32`` GPU depth raycasting via ``mujoco_warp.rays``
  - Disabled ordinary fall termination + 25% ground-lying initialization + random 2000N x 0.3s
    knockdown impulses tagged with ``impact_break=True`` (excluded from WM k=8 windows)
  - Outputs exact tensor specs: ``o_hist (990D)``, ``s_inter (27D)``, ``e_err (32D)``,
    ``lidar (103D)``, ``m_t (99D)``, ``xi (41D)``, ``x_wm (155D)``, ``x_task (187D)``,
    ``depth_8f (8x18x32)`` and single uint8 ``depth_u8 (18x32)`` for replay.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from bemimic.config.schema import BeMimicConfig
from bemimic.data.terrain_infer import BODY_RADII_14, MAX_INFERRED_BOXES
from bemimic.envs.depth_sensor import WarpDepthCamera

if TYPE_CHECKING:
    from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import (
    G1_ACTION_SCALE_DEFAULT,
    G1_ARMATURE,
    G1_DAMPING,
    G1_DEFAULT_JOINT_POS,
    G1_EFFORT_LIMIT,
    G1_JOINT_NAMES,
    G1_NUM_JOINTS,
    G1_STIFFNESS,
    G1_TRACKED_BODY_NAMES,
    IDX_L_ANKLE,
    IDX_L_WRIST,
    IDX_PELVIS,
    IDX_R_ANKLE,
    IDX_R_WRIST,
    IDX_TORSO,
)
from bemimic.envs.objects import (
    OBJECT_BODY_NAME,
    OBJECT_JOINT_NAME,
    add_carry_box_to_spec,
    compute_s_inter_27,
)
from bemimic.envs.rewards import compute_aux_safety_reward, compute_mb_reward
from bemimic.envs.terrains import ProceduralTerrainArena, TerrainGridSpec
from bemimic.utils.math3d import (
    heading_yaw_from_quat,
    quat_apply,
    quat_apply_inv,
    quat_conj,
    quat_from_yaw,
    quat_mul,
    quat_to_rot6d,
    so3_log_from_quats,
    tilt_angle_from_gravity,
)


class G1WarpEnv:
    """High-throughput GPU Unitree G1 environment on MuJoCo-Warp."""

    def __init__(
        self,
        cfg: BeMimicConfig,
        motion_bank: G1MotionBank,
        device: torch.device | str = "cuda:0",
        num_envs: int | None = None,
        eval_mode: bool = False,
    ) -> None:
        self.cfg = cfg
        self.env_cfg = cfg.env
        self.model_cfg = cfg.model
        self.device = torch.device(device)
        self.num_envs = num_envs or cfg.env.num_envs
        self.eval_mode = eval_mode
        self.bank = motion_bank

        self.dt_ctrl = 1.0 / self.env_cfg.control_hz
        self.dt_sim = self.dt_ctrl / self.env_cfg.sim_substeps
        self.max_ep_steps = int(round(self.env_cfg.episode_length_s * self.env_cfg.control_hz))
        self.wp_device = f"cuda:{self.device.index or 0}" if self.device.type == "cuda" else "cpu"

        # 1. Build MuJoCo MjSpec: Unitree G1 + 7-family procedural terrain + carryable rigid box
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg

        spec = get_g1_robot_cfg().spec_fn()
        spec.option.timestep = self.dt_sim
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.iterations = 4
        spec.option.ls_iterations = 8

        self.terrain = ProceduralTerrainArena(TerrainGridSpec(), seed=cfg.train.seed)
        self.terrain.populate_mj_spec(spec, enable_terrains=self.env_cfg.enable_terrains)
        self.terrain.to_device(self.device)

        if self.env_cfg.enable_objects:
            add_carry_box_to_spec(spec, half_extent=0.14, mass_kg=3.0)

        # Add 16 per-world multi-size mocap static support boxes for PartyMimic terrain_infer geometry (group=5 -> physics + depth rays!)
        # Multi-size tiered palette prevents inflating narrow stairs/ledges into giant cubes that clip G1's thighs/pelvis:
        #   0..3:  large platform/step (0.26, 0.26, 0.16)  [kind_bucket=0]
        #   4..7:  medium step/box     (0.18, 0.18, 0.12)  [kind_bucket=0]
        #   8..10: compact/narrow step (0.13, 0.13, 0.08)  [kind_bucket=0]
        #   11..12: seat block         (0.20, 0.22, 0.15)  [kind_bucket=1]
        #   13..15: hand ledge / rung  (0.10, 0.20, 0.035) [kind_bucket=2]
        self._mocap_box_halfsizes_np = np.zeros((MAX_INFERRED_BOXES, 3), dtype=np.float32)
        self._mocap_slot_kind_np = np.zeros((MAX_INFERRED_BOXES,), dtype=np.int64)
        for bi in range(MAX_INFERRED_BOXES):
            if bi < 4:
                hs = (0.26, 0.26, 0.16)
                k_bkt = 0
                rgba = [0.64, 0.50, 0.34, 1.0]
            elif bi < 8:
                hs = (0.18, 0.18, 0.12)
                k_bkt = 0
                rgba = [0.68, 0.55, 0.38, 1.0]
            elif bi < 11:
                hs = (0.13, 0.13, 0.08)
                k_bkt = 0
                rgba = [0.72, 0.60, 0.42, 1.0]
            elif bi < 13:
                hs = (0.20, 0.22, 0.15)
                k_bkt = 1
                rgba = [0.46, 0.58, 0.44, 1.0]
            else:
                hs = (0.10, 0.20, 0.035)
                k_bkt = 2
                rgba = [0.56, 0.44, 0.62, 1.0]
            self._mocap_box_halfsizes_np[bi] = hs
            self._mocap_slot_kind_np[bi] = k_bkt
            mb = spec.worldbody.add_body()
            mb.name = f"inferred_box_{bi:02d}"
            mb.mocap = True
            mb.pos = [0.0, 0.0, -10.0]
            mg = mb.add_geom()
            mg.name = f"inferred_box_geom_{bi:02d}"
            mg.type = mujoco.mjtGeom.mjGEOM_BOX
            mg.size = list(hs)
            mg.group = 5  # Intersected by BOTH robot contacts AND real-time mjw.rays depth camera!
            mg.contype = 1
            mg.conaffinity = 1
            mg.friction = [1.0, 0.005, 0.0001]
            mg.rgba = rgba

        # Apply official mjlab Unitree G1 29-DoF rotor armatures, PD gains, and per-joint effort limits
        arm_map = dict(zip(G1_JOINT_NAMES, G1_ARMATURE))
        for j in spec.joints:
            if j.name in arm_map:
                j.armature = max(float(j.armature), float(arm_map[j.name]))

        for jname, kp_val, kd_val, eff_val in zip(G1_JOINT_NAMES, G1_STIFFNESS, G1_DAMPING, G1_EFFORT_LIMIT):
            act = spec.add_actuator()
            act.name = f"pd_{jname}"
            act.target = jname
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = float(kp_val)
            act.biasprm[0] = 0.0
            act.biasprm[1] = -float(kp_val)
            act.biasprm[2] = -float(kd_val)
            act.forcelimited = True
            act.forcerange = [-float(eff_val), float(eff_val)]

        self.mj_model = spec.compile()
        self._resolve_model_indices()

        # Upload model & create batched GPU Warp data
        with wp.ScopedDevice(self.wp_device):
            self.m_wp = mjw.put_model(self.mj_model)
            self.d_wp = mjw.make_data(
                self.mj_model,
                nworld=self.num_envs,
                nconmax=self.env_cfg.nconmax_per_env,
                njmax=self.env_cfg.njmax_per_env,
            )

        # Zero-copy PyTorch views of MuJoCo-Warp GPU buffers
        self.qpos = wp.to_torch(self.d_wp.qpos)       # [N, nq]
        self.qvel = wp.to_torch(self.d_wp.qvel)       # [N, nv]
        self.ctrl = wp.to_torch(self.d_wp.ctrl)       # [N, nu]
        self.xpos = wp.to_torch(self.d_wp.xpos)       # [N, nbody, 3]
        self.xquat = wp.to_torch(self.d_wp.xquat)     # [N, nbody, 4]
        self.cvel = wp.to_torch(self.d_wp.cvel)       # [N, nbody, 6] (ang_vel[0:3], lin_vel[3:6])
        self.xfrc_applied = wp.to_torch(self.d_wp.xfrc_applied)  # [N, nbody, 6]
        self.mocap_pos = wp.to_torch(self.d_wp.mocap_pos)        # [N, 16, 3]
        self.mocap_quat = wp.to_torch(self.d_wp.mocap_quat)      # [N, 16, 4]
        self.mocap_box_hs = torch.from_numpy(self._mocap_box_halfsizes_np).to(self.device)  # [16, 3]
        self.mocap_slot_kind = torch.from_numpy(self._mocap_slot_kind_np).to(self.device)   # [16]
        self._body_radii_14 = torch.from_numpy(BODY_RADII_14).to(self.device)               # [14]
        self._body_top_margin_14 = torch.tensor(
            [
                0.045,  # pelvis (may sit on seat)
                0.005,  # l_hip
                0.005,  # l_knee
                0.055,  # l_ankle (may stand on step)
                0.005,  # r_hip
                0.005,  # r_knee
                0.055,  # r_ankle (may stand on step)
                0.005,  # torso
                0.005,  # l_sh
                0.005,  # l_elbow
                0.050,  # l_wrist (may brace on ledge)
                0.005,  # r_sh
                0.005,  # r_elbow
                0.050,  # r_wrist (may brace on ledge)
            ],
            device=self.device,
            dtype=torch.float32,
        )
        self.active_box_top_z = torch.full((self.num_envs, MAX_INFERRED_BOXES), -10.0, device=self.device)
        self.env_has_inferred_terrain = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Real-time Step-0 8x18x32 GPU depth sensor
        self.depth_cam = WarpDepthCamera(
            num_envs=self.num_envs,
            device=self.device,
            height=self.model_cfg.depth_height,
            width=self.model_cfg.depth_width,
            num_frames=self.model_cfg.depth_frames,
            update_stride=self.env_cfg.depth_update_stride,
            invalid_depth_m=self.env_cfg.depth_invalid_m,
            noise_std_m=self.env_cfg.depth_noise_std_m,
        )

        # Constants on GPU
        self.default_q = torch.tensor(G1_DEFAULT_JOINT_POS, device=self.device, dtype=torch.float32)
        self.kp = torch.tensor(G1_STIFFNESS, device=self.device, dtype=torch.float32)
        self.kd = torch.tensor(G1_DAMPING, device=self.device, dtype=torch.float32)
        self.action_scale = torch.tensor(G1_ACTION_SCALE_DEFAULT, device=self.device, dtype=torch.float32)
        self.gravity_w = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32)

        # Per-env episode & domain randomization buffers
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.clip_frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ep_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_tau_cmd = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.impact_cooldown = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.spawn_origin = torch.zeros((self.num_envs, 3), device=self.device)
        self.ref_origin_xy = torch.zeros((self.num_envs, 2), device=self.device)

        self.prev_action = torch.zeros((self.num_envs, G1_NUM_JOINTS), device=self.device)
        self.lag_buffer = torch.zeros((self.num_envs, 5, G1_NUM_JOINTS), device=self.device)
        self.action_lag = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.proprio_hist = torch.zeros(
            (self.num_envs, self.model_cfg.proprio_history_len, self.model_cfg.proprio_step_dim),
            device=self.device,
        )

        # Domain randomization context xi (41D)
        # friction(1) + j_bias(29) + com(3) + wrist_load(2) + pd_scale(1) + obj_phys(5: mass,fric,sx,sy,sz)
        self.xi = torch.zeros((self.num_envs, self.model_cfg.phys_ctx_dim), device=self.device)
        self.pd_scale = torch.ones((self.num_envs, 1), device=self.device)
        self.joint_bias = torch.zeros((self.num_envs, G1_NUM_JOINTS), device=self.device)
        self.wrist_loads = torch.zeros((self.num_envs, 2), device=self.device)

        # Carryable box state
        self.obj_present = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.obj_goal_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_half_size = torch.full((self.num_envs,), 0.14, device=self.device)

        # Knockdown impulse scheduler (I-BFM 2000N x 0.3s)
        self.knockdown_steps_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.knockdown_force_vec = torch.zeros((self.num_envs, 3), device=self.device)
        self.curriculum_level = 0.25
        self.global_iter = 0

        # SuperMimic Return-Based Reset Sampler (Plan A-Turbo): per-clip difficulty tracking on GPU
        self.clip_ret_ema = torch.full((self.bank.num_clips,), 0.5, device=self.device)
        self.clip_hard_mass = torch.ones((self.bank.num_clips,), device=self.device)
        self.ep_ret_sum = torch.zeros((self.num_envs,), device=self.device)
        self.ep_up_steps = torch.zeros((self.num_envs,), device=self.device)

        # True SuperMimic 5-Height-Bin Frame-Bin RSI for recovery getup waves (100% real mocap frames!)
        # Bins: [0.00,0.25), [0.25,0.40), [0.40,0.55), [0.55,0.68), [0.68, inf) + active rising getup pool
        self.rec_bin_ret_ema = torch.tensor([0.05, 0.15, 0.25, 0.50, 0.90], device=self.device)
        self.env_rec_bin = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._rec_bin_cids: list[torch.Tensor] = []
        self._rec_bin_fids: list[torch.Tensor] = []
        self._rec_rising_cids = torch.empty(0, dtype=torch.long, device=self.device)
        self._rec_rising_fids = torch.empty(0, dtype=torch.long, device=self.device)
        self._build_recovery_frame_bins()

        self.reset()
        # Stagger episode step counters at init so 4096 envs stay stationary (no synchronized reset waves!)
        if not self.eval_mode:
            self.ep_step.copy_(torch.randint(0, max(1, self.max_ep_steps), (self.num_envs,), device=self.device))

    def _resolve_model_indices(self) -> None:
        m = self.mj_model
        j_qpos = []
        j_qvel = []
        j_lo = []
        j_hi = []
        for n in G1_JOINT_NAMES:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            assert jid >= 0, f"Joint {n} not found in G1 MjModel"
            j_qpos.append(int(m.jnt_qposadr[jid]))
            j_qvel.append(int(m.jnt_dofadr[jid]))
            lo, hi = m.jnt_range[jid]
            j_lo.append(float(lo) if hi > lo else -3.14)
            j_hi.append(float(hi) if hi > lo else 3.14)
        self.j_qpos_idx = torch.tensor(j_qpos, dtype=torch.long, device=self.device)
        self.j_qvel_idx = torch.tensor(j_qvel, dtype=torch.long, device=self.device)
        self.joint_lower = torch.tensor(j_lo, dtype=torch.float32, device=self.device)
        self.joint_upper = torch.tensor(j_hi, dtype=torch.float32, device=self.device)

        b_ids = []
        for n in G1_TRACKED_BODY_NAMES:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
            assert bid >= 0, f"Body {n} not found in G1 MjModel"
            b_ids.append(bid)
        self.body_ids = torch.tensor(b_ids, dtype=torch.long, device=self.device)
        self.pelvis_bid = int(b_ids[IDX_PELVIS])
        self.torso_bid = int(b_ids[IDX_TORSO])
        self.lwrist_bid = int(b_ids[IDX_L_WRIST])
        self.rwrist_bid = int(b_ids[IDX_R_WRIST])

        # Object body & freejoint addresses if present
        self.obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY_NAME)
        if self.obj_bid >= 0:
            ojid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_JOINT_NAME)
            self.obj_qpos_adr = int(m.jnt_qposadr[ojid])
            self.obj_qvel_adr = int(m.jnt_dofadr[ojid])
        else:
            self.obj_qpos_adr = -1
            self.obj_qvel_adr = -1

    @torch.no_grad()
    def _build_recovery_frame_bins(self) -> None:
        """Index 100%-real recovery mocap frames into 5 pelvis-height bins + active rising getup pool."""
        rec_cids = self.bank.skill_clip_indices.get("recovery")
        edges = ((0.0, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.68), (0.68, 10.0))
        bin_c: list[list[torch.Tensor]] = [[] for _ in edges]
        bin_f: list[list[torch.Tensor]] = [[] for _ in edges]
        rise_c: list[torch.Tensor] = []
        rise_f: list[torch.Tensor] = []
        if rec_cids is not None and rec_cids.numel() > 0:
            for cid in rec_cids.tolist():
                off = int(self.bank.clip_offsets[cid].item())
                ws = int(self.bank.clip_win_starts[cid].item())
                we = int(self.bank.clip_win_stops[cid].item())
                if we <= ws:
                    continue
                pz = self.bank.body_pos_w[off + ws : off + we + 1, IDX_PELVIS, 2]
                local_f = torch.arange(ws, we + 1, dtype=torch.long, device=self.device)
                for bi, (lo, hi) in enumerate(edges):
                    idx = torch.nonzero((pz >= lo) & (pz < hi), as_tuple=False).squeeze(-1)
                    if idx.numel() > 0:
                        bin_c[bi].append(torch.full((idx.numel(),), cid, dtype=torch.long, device=self.device))
                        bin_f[bi].append(local_f[idx])
                # Active rising getup transitions: currently low (<0.60m) and rises >= 8cm within 40 frames (0.8s)
                if pz.numel() > 40:
                    r_mask = (pz[:-40] < 0.60) & (pz[40:] > pz[:-40] + 0.08)
                    r_idx = torch.nonzero(r_mask, as_tuple=False).squeeze(-1)
                    if r_idx.numel() > 0:
                        rise_c.append(torch.full((r_idx.numel(),), cid, dtype=torch.long, device=self.device))
                        rise_f.append(local_f[r_idx])
        self._rec_bin_cids = [
            torch.cat(c_l, dim=0) if c_l else torch.empty(0, dtype=torch.long, device=self.device)
            for c_l in bin_c
        ]
        self._rec_bin_fids = [
            torch.cat(f_l, dim=0) if f_l else torch.empty(0, dtype=torch.long, device=self.device)
            for f_l in bin_f
        ]
        if rise_c:
            self._rec_rising_cids = torch.cat(rise_c, dim=0)
            self._rec_rising_fids = torch.cat(rise_f, dim=0)

    def _sample_return_based_clips_and_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """SuperMimic Return-Based Reset Sampler + 5-Height-Bin Adaptive Frame-Bin RSI for recovery."""
        weights = self.cfg.data.skill_weights or {s: 1.0 for s in self.bank.SKILL_NAMES}
        avail = [(s, float(weights.get(s, 0.0))) for s in self.bank.SKILL_NAMES if len(self.bank.skill_clip_indices[s]) > 0]
        probs = torch.tensor([w for _, w in avail], device=self.device, dtype=torch.float32)
        if probs.sum() <= 0:
            probs = torch.ones_like(probs)
        probs = probs / probs.sum()
        chosen_bucket = torch.multinomial(probs, num_samples=n, replacement=True)

        clip_ids = torch.empty(n, dtype=torch.long, device=self.device)
        frames = torch.empty(n, dtype=torch.long, device=self.device)
        rec_bins = torch.full((n,), -1, dtype=torch.long, device=self.device)

        for bi, (s, _) in enumerate(avail):
            mask = chosen_bucket == bi
            cnt = int(mask.sum().item())
            if cnt == 0:
                continue
            if s == "recovery" and self.env_cfg.use_frame_bin_rsi and any(t.numel() > 0 for t in self._rec_bin_cids):
                # 5-Height-Bin adaptive wave: 25% uniform + 55% softmax(-6*bin_ret_ema) + 20% active rising getup
                non_empty = torch.tensor(
                    [1.0 if t.numel() > 0 else 0.0 for t in self._rec_bin_cids], device=self.device
                )
                p_uni = non_empty / non_empty.sum().clamp_min(1.0)
                p_hard = torch.softmax(-6.0 * self.rec_bin_ret_ema, dim=0) * non_empty
                p_hard = p_hard / p_hard.sum().clamp_min(1.0e-8)
                p_bin = (0.3125 * p_uni + 0.6875 * p_hard).clamp_min(1.0e-8)
                p_bin = p_bin / p_bin.sum()

                idx_all = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                use_rise = (
                    (torch.rand(cnt, device=self.device) < 0.20)
                    if self._rec_rising_cids.numel() > 0
                    else torch.zeros(cnt, dtype=torch.bool, device=self.device)
                )
                if use_rise.any():
                    r_sub = idx_all[use_rise]
                    pick = torch.randint(0, self._rec_rising_cids.numel(), (r_sub.numel(),), device=self.device)
                    c_r = self._rec_rising_cids[pick]
                    f_r = self._rec_rising_fids[pick]
                    clip_ids[r_sub] = c_r
                    frames[r_sub] = f_r
                    # Assign corresponding height bin for tracking
                    pz_r = self.bank.body_pos_w[self.bank.get_global_indices(c_r, f_r), IDX_PELVIS, 2]
                    rec_bins[r_sub] = torch.bucketize(
                        pz_r, torch.tensor([0.25, 0.40, 0.55, 0.68], device=self.device)
                    )
                if (~use_rise).any():
                    b_sub = idx_all[~use_rise]
                    chosen_b = torch.multinomial(p_bin, num_samples=b_sub.numel(), replacement=True)
                    for b_i in range(5):
                        bm = chosen_b == b_i
                        if not bm.any():
                            continue
                        sub_i = b_sub[bm]
                        pool_c = self._rec_bin_cids[b_i]
                        pool_f = self._rec_bin_fids[b_i]
                        pick = torch.randint(0, pool_c.numel(), (sub_i.numel(),), device=self.device)
                        clip_ids[sub_i] = pool_c[pick]
                        frames[sub_i] = pool_f[pick]
                        rec_bins[sub_i] = b_i
                continue

            pool = self.bank.skill_clip_indices[s]
            m = len(pool)
            if m <= 1:
                c_sel = pool[0].expand(cnt)
            else:
                p_uni = torch.full((m,), 1.0 / float(m), device=self.device)
                r_pool = self.clip_ret_ema[pool]
                p_hard = torch.softmax(-8.0 * r_pool, dim=0)
                hm = self.clip_hard_mass[pool].clamp_min(1.0e-4)
                p_hist = hm / hm.sum()
                p_mix = (0.50 * p_uni + 0.40 * p_hard + 0.10 * p_hist).clamp_min(1.0e-8)
                p_mix = p_mix / p_mix.sum()
                ridx = torch.multinomial(p_mix, num_samples=cnt, replacement=True)
                c_sel = pool[ridx]
            clip_ids[mask] = c_sel
            starts = self.bank.clip_win_starts[c_sel]
            stops = self.bank.clip_win_stops[c_sel].clamp_min(starts + 1)
            frames[mask] = starts + (torch.rand(cnt, device=self.device) * (stops - starts).float()).long()

        return clip_ids, frames, rec_bins

    def set_training_progress(self, iteration: int, total_iters: int) -> None:
        self.global_iter = iteration
        if self.env_cfg.terrain_curriculum:
            self.curriculum_level = min(1.0, 0.25 + 0.75 * (iteration / max(1.0, total_iters * 0.5)))

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        forced_clips: torch.Tensor | None = None,
        forced_frames: torch.Tensor | None = None,
        forced_lying: torch.Tensor | None = None,
        forced_spawns: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        n = env_ids.numel()
        if n == 0:
            return self.get_observations()

        rec_bins = torch.full((n,), -1, dtype=torch.long, device=self.device)
        if forced_clips is not None:
            cids = forced_clips.to(self.device)
            fids = (
                forced_frames.to(self.device)
                if forced_frames is not None
                else self.bank.clip_win_starts[cids].clone()
            )
        elif (
            (not self.eval_mode)
            and (self.env_cfg.use_frame_bin_rsi or (self.cfg.train.plan_a_use_return_reset and self.global_iter >= 100))
        ):
            cids, fids, rec_bins = self._sample_return_based_clips_and_frames(n)
        else:
            cids, fids = self.bank.sample_clips_and_frames(
                n,
                skill_weights=self.cfg.data.skill_weights,
                start_at_zero=self.eval_mode,
            )

        self.clip_ids[env_ids] = cids
        self.clip_frames[env_ids] = fids
        self.env_rec_bin[env_ids] = rec_bins
        self.ep_step[env_ids] = 0
        self.ep_ret_sum[env_ids] = 0.0
        self.ep_up_steps[env_ids] = 0.0
        self.knockdown_steps_left[env_ids] = 0
        self.knockdown_force_vec[env_ids] = 0.0

        # Terrain patch spawn based on clip skill:
        # Clips with PartyMimic-inferred terrain boxes spawn on the flat patch so their exact inferred mocap boxes
        # provide 100% collision-consistent support geometry without clashing with static stairs!
        skill_ids = self.bank.clip_skill_ids[cids]
        num_boxes = self.bank.clip_num_boxes[cids]
        has_inf_boxes = num_boxes > 0
        self.env_has_inferred_terrain[env_ids] = has_inf_boxes
        if forced_spawns is not None:
            spawns = forced_spawns.to(self.device)
        else:
            spawns = self.terrain.get_spawn_for_skill(skill_ids, curriculum_level=self.curriculum_level)
            if has_inf_boxes.any():
                flat_spawns = self.terrain.get_spawn_for_skill(
                    torch.zeros_like(skill_ids), curriculum_level=0.0
                )
                # Force row 0 (flat patch) so inferred boxes rest cleanly on z=0
                flat_center = self.terrain._centers_gpu[0, torch.randint(0, self.terrain.spec.num_cols, (n,), device=self.device)].clone()
                flat_center[:, 1] += (torch.rand(n, device=self.device) - 0.5) * 1.2
                _ = flat_spawns
                spawns = torch.where(has_inf_boxes[:, None], flat_center, spawns)
        self.spawn_origin[env_ids] = spawns

        # Position the 16 per-world mocap boxes for PartyMimic inferred terrain geometry
        # with multi-size/kind slot matching AND t=0 zero-penetration filtering against all 14 G1 bodies!
        clip_boxes = self.bank.clip_terrain_boxes[cids]  # [n, 16, 7] -> cx,cy,cz,hx,hy,hz,kind
        gidx = self.bank.get_global_indices(cids, fids)
        ref_bp0 = self.bank.body_pos_w[gidx].clone()  # [n, 14, 3]
        ref_root_pos = ref_bp0[:, IDX_PELVIS]
        ref_root_quat = self.bank.body_quat_w[gidx, IDX_PELVIS]
        ref_q = self.bank.joint_pos[gidx]
        ref_qd = self.bank.joint_vel[gidx]
        ref_lin = self.bank.body_lin_vel_w[gidx, IDX_PELVIS]
        ref_ang = self.bank.body_ang_vel_w[gidx, IDX_PELVIS]

        self.ref_origin_xy[env_ids] = ref_root_pos[:, :2]
        delta_xy = spawns[:, :2] - ref_root_pos[:, :2]  # [n, 2]
        ref_bp0[:, :, 0:2] += delta_xy[:, None, :]

        parked_mpos = torch.stack(
            [
                spawns[:, 0:1].expand(-1, MAX_INFERRED_BOXES),
                spawns[:, 1:2].expand(-1, MAX_INFERRED_BOXES),
                torch.full((n, MAX_INFERRED_BOXES), -10.0, device=self.device),
            ],
            dim=-1,
        )
        mpos_final = parked_mpos.clone()
        top_z_final = torch.full((n, MAX_INFERRED_BOXES), -10.0, device=self.device)

        if has_inf_boxes.any():
            inf_local = torch.nonzero(has_inf_boxes, as_tuple=False).squeeze(-1)
            m_inf = inf_local.numel()
            cb = clip_boxes[inf_local]                    # [m_inf, 16, 7]
            nb = num_boxes[inf_local]                     # [m_inf]
            dxy = delta_xy[inf_local]                     # [m_inf, 2]
            bp0_inf = ref_bp0[inf_local]                  # [m_inf, 14, 3]

            slot_used = torch.zeros((m_inf, MAX_INFERRED_BOXES), dtype=torch.bool, device=self.device)
            out_mpos = parked_mpos[inf_local].clone()     # [m_inf, 16, 3]
            out_top_z = torch.full((m_inf, MAX_INFERRED_BOXES), -10.0, device=self.device)
            out_active = torch.zeros((m_inf, MAX_INFERRED_BOXES), dtype=torch.bool, device=self.device)
            ar_m = torch.arange(m_inf, device=self.device)

            shx_all = self.mocap_box_hs[:, 0][None, :]    # [1, 16]
            shy_all = self.mocap_box_hs[:, 1][None, :]    # [1, 16]
            shz_all = self.mocap_box_hs[:, 2][None, :]    # [1, 16]
            sk_all = self.mocap_slot_kind[None, :]        # [1, 16]

            max_nb = int(nb.max().item())
            for j in range(min(max_nb, MAX_INFERRED_BOXES)):
                valid_j = j < nb
                if not valid_j.any():
                    break
                bx_j = cb[:, j, 0] + dxy[:, 0]
                by_j = cb[:, j, 1] + dxy[:, 1]
                top_z_j = cb[:, j, 2] + cb[:, j, 5]
                hx_j = cb[:, j, 3:4]
                hy_j = cb[:, j, 4:5]
                hz_j = cb[:, j, 5:6]
                kind_j = cb[:, j, 6:7].long().clamp(0, 2)

                # Prefer exact kind bucket and closest half-size without inflating narrow steps into wide blocks
                cost = (
                    (shx_all - hx_j).abs()
                    + (shy_all - hy_j).abs()
                    + 0.5 * (shz_all - hz_j).abs()
                    + 2.0 * torch.relu(shx_all - hx_j - 0.04)
                    + 2.0 * torch.relu(shy_all - hy_j - 0.04)
                    + 1.0 * (sk_all != kind_j).float()
                    + 1.0e6 * slot_used.float()
                )
                best_s = cost.argmin(dim=-1)  # [m_inf]
                v_idx = torch.nonzero(valid_j, as_tuple=False).squeeze(-1)
                bs_v = best_s[v_idx]
                slot_used[v_idx, bs_v] = True
                out_active[v_idx, bs_v] = True
                out_top_z[v_idx, bs_v] = top_z_j[v_idx]
                out_mpos[v_idx, bs_v, 0] = bx_j[v_idx]
                out_mpos[v_idx, bs_v, 1] = by_j[v_idx]
                out_mpos[v_idx, bs_v, 2] = top_z_j[v_idx] - self.mocap_box_hs[bs_v, 2]

            # t=0 Zero-Penetration Check: park any mocap box whose interior intersects any of the 14 G1 bodies at spawn
            dx_pen = (bp0_inf[:, :, None, 0] - out_mpos[:, None, :, 0]).abs() - (
                self.mocap_box_hs[None, None, :, 0] + self._body_radii_14[None, :, None]
            )
            dy_pen = (bp0_inf[:, :, None, 1] - out_mpos[:, None, :, 1]).abs() - (
                self.mocap_box_hs[None, None, :, 1] + self._body_radii_14[None, :, None]
            )
            below_top = bp0_inf[:, :, None, 2] < (out_top_z[:, None, :] - self._body_top_margin_14[None, :, None])
            above_bot = bp0_inf[:, :, None, 2] > (
                out_mpos[:, None, :, 2] - self.mocap_box_hs[None, None, :, 2] - self._body_radii_14[None, :, None]
            )
            box_collides = ((dx_pen < 0.0) & (dy_pen < 0.0) & below_top & above_bot).any(dim=1)  # [m_inf, 16]
            keep = out_active & (~box_collides)
            out_mpos = torch.where(keep[:, :, None], out_mpos, parked_mpos[inf_local])
            out_top_z = torch.where(keep, out_top_z, torch.full_like(out_top_z, -10.0))
            _ = ar_m
            mpos_final[inf_local] = out_mpos
            top_z_final[inf_local] = out_top_z

        self.mocap_pos[env_ids] = mpos_final
        self.mocap_quat[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        self.active_box_top_z[env_ids] = top_z_final

        # Shift XY to spawn patch and Z above local ground height (clamp >= 0.08m so real lying frames don't drop from 0.26m!)
        init_pos = spawns.clone()
        ground_z = self.terrain.sample_heights_bilinear(init_pos[:, :2])
        init_pos[:, 2] = ground_z + ref_root_pos[:, 2].clamp(0.08, 1.8) + 0.01
        init_quat = ref_root_quat.clone()
        init_quat = init_quat / torch.linalg.vector_norm(init_quat, dim=-1, keepdim=True).clamp_min(1e-6)
        init_q = torch.clamp(ref_q, self.joint_lower.unsqueeze(0), self.joint_upper.unsqueeze(0))
        init_qd = ref_qd.clamp(-12.0, 12.0)
        init_lin = ref_lin.clamp(-5.0, 5.0)
        init_ang = ref_ang.clamp(-8.0, 8.0)

        # Stage-2A Dual-Track Getup Split:
        #   - Random supine/prone ground-lying init (do_lie): ALWAYS Env 2 (tau_cmd=1.0, static standing goal)
        #   - Real recovery mocap clips (273 Lie_Down_to_Stand / Prone_to_Stand):
        #       * recovery_goal_only_prob (50%): Env 2 (tau_cmd=1.0, static standing goal -> autonomous getup)
        #       * 1 - recovery_goal_only_prob (50%): Env 1 (tau_cmd=0.0, step-by-step real getup tracking!)
        in_phase2 = self.global_iter >= self.env_cfg.knockdown_start_iter
        is_recovery_skill = skill_ids == 4
        if forced_lying is not None:
            do_lie = forced_lying.to(self.device)
        elif not self.eval_mode:
            do_lie = torch.zeros(n, dtype=torch.bool, device=self.device)
            if self.env_cfg.env2_lying_prob > 0.0 and is_recovery_skill.any():
                do_lie = is_recovery_skill & (torch.rand(n, device=self.device) < self.env_cfg.env2_lying_prob)
            if in_phase2 and self.env_cfg.lying_init_prob > 0.0:
                p2_prog = min(1.0, (self.global_iter - self.env_cfg.knockdown_start_iter) / 400.0)
                eff_lie_prob = self.env_cfg.lying_init_prob * p2_prog
                do_lie = do_lie | (torch.rand(n, device=self.device) < eff_lie_prob)
        else:
            do_lie = torch.zeros(n, dtype=torch.bool, device=self.device)

        if not self.eval_mode:
            is_goal_only_rec = is_recovery_skill & (
                torch.rand(n, device=self.device) < self.env_cfg.recovery_goal_only_prob
            )
        else:
            is_goal_only_rec = torch.zeros(n, dtype=torch.bool, device=self.device)
        is_env2 = is_goal_only_rec | do_lie
        self.env_tau_cmd[env_ids] = torch.where(
            is_env2,
            torch.ones((n,), device=self.device),
            torch.zeros((n,), device=self.device),
        )
        self.impact_cooldown[env_ids] = 0

        if do_lie.any():
            # Randomly supine or prone resting cleanly on local ground (0.16m avoids 0.30m slam bounce!)
            lie_idx = torch.nonzero(do_lie, as_tuple=False).squeeze(-1)
            m_lie = lie_idx.numel()
            is_prone = torch.rand(m_lie, device=self.device) < 0.5
            pitch = torch.where(is_prone, torch.full((m_lie,), 1.48, device=self.device), torch.full((m_lie,), -1.48, device=self.device))
            yaw = (torch.rand(m_lie, device=self.device) - 0.5) * 2.0 * math.pi
            cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
            cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
            q_lie = torch.stack([cp * cy, -sp * sy, sp * cy, cp * sy], dim=-1)
            init_pos[lie_idx, 2] = ground_z[lie_idx] + 0.16
            init_quat[lie_idx] = q_lie
            init_q[lie_idx] = torch.clamp(
                self.default_q.unsqueeze(0) + torch.randn((m_lie, G1_NUM_JOINTS), device=self.device) * 0.15,
                self.joint_lower.unsqueeze(0),
                self.joint_upper.unsqueeze(0),
            )
            init_qd[lie_idx] = 0.0
            init_lin[lie_idx] = 0.0
            init_ang[lie_idx] = 0.0
            # Track random flat-lying episodes in bin 0
            self.env_rec_bin[env_ids[lie_idx]] = 0

        # Write robot state into MuJoCo-Warp qpos / qvel
        self.qpos[env_ids, 0:3] = init_pos
        self.qpos[env_ids, 3:7] = init_quat
        self.qpos[env_ids[:, None], self.j_qpos_idx[None, :]] = init_q
        self.qvel[env_ids, 0:3] = init_lin
        self.qvel[env_ids, 3:6] = init_ang
        self.qvel[env_ids[:, None], self.j_qvel_idx[None, :]] = init_qd

        # Domain randomization parameters -> xi (41D)
        if not self.eval_mode:
            fric = torch.empty((n, 1), device=self.device).uniform_(0.5, 1.3)
            jbias = torch.randn((n, G1_NUM_JOINTS), device=self.device) * 0.02
            com = torch.randn((n, 3), device=self.device) * 0.015
            wload = torch.empty((n, 2), device=self.device).uniform_(*self.env_cfg.wrist_load_range_kg)
            pd_sc = torch.empty((n, 1), device=self.device).uniform_(0.85, 1.15)
            lag = torch.randint(self.env_cfg.action_lag_range[0], self.env_cfg.action_lag_range[1] + 1, (n,), device=self.device)
        else:
            fric = torch.ones((n, 1), device=self.device)
            jbias = torch.zeros((n, G1_NUM_JOINTS), device=self.device)
            com = torch.zeros((n, 3), device=self.device)
            wload = torch.zeros((n, 2), device=self.device)
            pd_sc = torch.ones((n, 1), device=self.device)
            lag = torch.ones(n, dtype=torch.long, device=self.device)

        self.joint_bias[env_ids] = jbias
        self.wrist_loads[env_ids] = wload
        self.pd_scale[env_ids] = pd_sc
        self.action_lag[env_ids] = lag

        # Configure carryable box strictly from real paired OmniRetarget object 7D poses (zero fabricated boxes!)
        has_obj = self.bank.clip_has_obj[cids] & self.env_cfg.enable_objects
        if self.obj_bid < 0:
            has_obj = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.obj_present[env_ids] = has_obj

        obj_mass = torch.empty((n, 1), device=self.device).uniform_(*self.env_cfg.object_mass_range)
        obj_fric = torch.empty((n, 1), device=self.device).uniform_(*self.env_cfg.object_friction_range)
        obj_sz = torch.empty((n, 3), device=self.device).uniform_(*self.env_cfg.object_size_range)
        self.obj_half_size[env_ids] = obj_sz[:, 0] * 0.5

        if self.obj_qpos_adr >= 0:
            # Use exact real OmniRetarget object 7D pose aligned with spawn patch delta_xy
            ref_obj_pos = self.bank.object_pos_w[gidx].clone()
            ref_obj_quat = self.bank.object_quat_w[gidx].clone()
            ref_obj_vel = self.bank.object_lin_vel_w[gidx].clone()
            ref_obj_pos[:, 0:2] += delta_xy
            ref_obj_gz = self.terrain.sample_heights_bilinear(ref_obj_pos[:, :2])
            ref_obj_pos[:, 2] = torch.maximum(ref_obj_pos[:, 2] + ref_obj_gz, ref_obj_gz + 0.145)

            # Spawn clearance check (>= 3 cm surface clearance from ankles/wrists/pelvis against 0.14m box)
            # eliminates t=1..2 depenetration explosion (c_impact / obj_vel spike) on carry clips!
            if has_obj.any():
                bp0_world = ref_bp0.clone()
                bp0_world[:, :, 2] += torch.where(has_inf_boxes, torch.zeros_like(ground_z), ground_z)[:, None] + 0.01
                diff_3d = (bp0_world - ref_obj_pos[:, None, :]).abs()  # [n, 14, 3]
                min_clear = 0.14 + self.env_cfg.carry_spawn_clearance_m + self._body_radii_14[None, :, None]
                ov = (min_clear - diff_3d).clamp_min(0.0)
                # Penetration occurs when all 3 axes overlap simultaneously
                is_overlap = (diff_3d < min_clear).all(dim=-1)  # [n, 14]
                max_xy_ov = torch.where(
                    is_overlap, torch.minimum(ov[:, :, 0], ov[:, :, 1]), torch.zeros_like(ov[:, :, 0])
                ).max(dim=-1).values  # [n]
                need_nudge = has_obj & (max_xy_ov > 0.0)
                if need_nudge.any():
                    pel_to_obj = ref_obj_pos[:, :2] - bp0_world[:, IDX_PELVIS, :2]
                    norm_xy = torch.linalg.vector_norm(pel_to_obj, dim=-1, keepdim=True)
                    fallback_dir = torch.tensor([1.0, 0.0], device=self.device).expand(n, 2)
                    dir_xy = torch.where(norm_xy > 1.0e-3, pel_to_obj / norm_xy.clamp_min(1.0e-3), fallback_dir)
                    nudge_dist = (max_xy_ov + 0.03).clamp(0.0, 0.22)
                    ref_obj_pos[:, :2] = torch.where(
                        need_nudge[:, None],
                        ref_obj_pos[:, :2] + dir_xy * nudge_dist[:, None],
                        ref_obj_pos[:, :2],
                    )
                    ref_obj_gz2 = self.terrain.sample_heights_bilinear(ref_obj_pos[:, :2])
                    ref_obj_pos[:, 2] = torch.maximum(ref_obj_pos[:, 2], ref_obj_gz2 + 0.145)
                    # Zero initial velocity on nudged boxes to avoid phantom impact impulse
                    ref_obj_vel = torch.where(need_nudge[:, None], torch.zeros_like(ref_obj_vel), ref_obj_vel)

                # Elevated carry box pedestal: if initial OmniRetarget box is elevated (> 17 cm above ground)
                # and not yet grasped by wrists (> 22 cm away), place a collision-free static mocap pedestal
                # (slot 8: compact 0.13x0.13x0.08) flush under the box so it doesn't free-fall onto G1!
                lw_dist = torch.linalg.vector_norm(bp0_world[:, IDX_L_WRIST] - ref_obj_pos, dim=-1)
                rw_dist = torch.linalg.vector_norm(bp0_world[:, IDX_R_WRIST] - ref_obj_pos, dim=-1)
                min_w_dist = torch.minimum(lw_dist, rw_dist)
                ped_top_z = ref_obj_pos[:, 2] - 0.14
                need_ped = has_obj & (~has_inf_boxes) & (ped_top_z > (ref_obj_gz + 0.03)) & (min_w_dist > 0.22)
                if need_ped.any():
                    ped_slot = 8
                    ped_hs = self.mocap_box_hs[ped_slot]  # (0.13, 0.13, 0.08)
                    ped_pos = torch.stack(
                        [ref_obj_pos[:, 0], ref_obj_pos[:, 1], ped_top_z - ped_hs[2]], dim=-1
                    )  # [n, 3]
                    # Zero-penetration check against all 14 G1 bodies at t=0
                    dx_p = (bp0_world[:, :, 0] - ped_pos[:, None, 0]).abs() - (ped_hs[0] + self._body_radii_14[None, :])
                    dy_p = (bp0_world[:, :, 1] - ped_pos[:, None, 1]).abs() - (ped_hs[1] + self._body_radii_14[None, :])
                    below_p = bp0_world[:, :, 2] < (ped_top_z[:, None] - 0.01)
                    above_p = bp0_world[:, :, 2] > (ped_pos[:, None, 2] - ped_hs[2] - self._body_radii_14[None, :])
                    ped_coll = ((dx_p < 0.0) & (dy_p < 0.0) & below_p & above_p).any(dim=1)
                    valid_ped = need_ped & (~ped_coll)
                    if valid_ped.any():
                        v_local = torch.nonzero(valid_ped, as_tuple=False).squeeze(-1)
                        v_env = env_ids[v_local]
                        self.mocap_pos[v_env, ped_slot] = ped_pos[v_local]
                        self.active_box_top_z[v_env, ped_slot] = ped_top_z[v_local]
                        ref_obj_vel[v_local] = 0.0

            parked_pos = torch.stack(
                [init_pos[:, 0], init_pos[:, 1], torch.full((n,), -10.0, device=self.device)], dim=-1
            )
            ident_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(n, 4)
            self.qpos[env_ids, self.obj_qpos_adr : self.obj_qpos_adr + 3] = torch.where(
                has_obj[:, None], ref_obj_pos, parked_pos
            )
            self.qpos[env_ids, self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = torch.where(
                has_obj[:, None], ref_obj_quat, ident_q
            )
            self.qvel[env_ids, self.obj_qvel_adr : self.obj_qvel_adr + 3] = torch.where(
                has_obj[:, None], ref_obj_vel.clamp(-1.5, 1.5), torch.zeros_like(ref_obj_vel)
            )
            self.qvel[env_ids, self.obj_qvel_adr + 3 : self.obj_qvel_adr + 6] = 0.0

            # Real goal position from final frame of the OmniRetarget clip
            last_gidx = self.bank.clip_offsets[cids] + (self.bank.clip_lengths[cids] - 1)
            goal_p = self.bank.object_pos_w[last_gidx].clone()
            goal_p[:, 0:2] += delta_xy
            goal_p[:, 2] += self.terrain.sample_heights_bilinear(goal_p[:, :2])
            self.obj_goal_pos[env_ids] = goal_p

        obj_phys = torch.cat([obj_mass, obj_fric, obj_sz], dim=-1) * has_obj.float()[:, None]
        self.xi[env_ids] = torch.cat([fric, jbias, com, wload, pd_sc, obj_phys], dim=-1)  # 41D

        init_act = ((init_q - self.default_q.unsqueeze(0)) / self.action_scale.unsqueeze(0)).clamp(-6.0, 6.0)
        self.prev_action[env_ids] = init_act
        self.lag_buffer[env_ids] = init_act.unsqueeze(1).expand(-1, self.lag_buffer.shape[1], -1)
        self.proprio_hist[env_ids] = 0.0
        self.xfrc_applied[env_ids] = 0.0

        # Propagate kinematics in MuJoCo-Warp & refresh depth camera
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.m_wp, self.d_wp)
        self.depth_cam.reset(env_ids)
        if self.env_cfg.enable_realtime_depth:
            self.depth_cam.render_step(
                self.m_wp,
                self.d_wp,
                self.xpos[:, self.torso_bid],
                self.xquat[:, self.torso_bid],
                force=True,
                add_noise=not self.eval_mode,
            )

        # Populate initial proprio history with current frame
        obs0 = self._compute_proprio_99()
        self.proprio_hist[env_ids] = obs0[env_ids, None, :].expand(-1, self.model_cfg.proprio_history_len, -1)
        return self.get_observations()

    def _get_ref_kinematics(self, frame_offset: int = 0) -> tuple[torch.Tensor, ...]:
        frames = self.clip_frames + frame_offset
        gidx = self.bank.get_global_indices(self.clip_ids, frames)
        ref_q = self.bank.joint_pos[gidx]
        ref_qd = self.bank.joint_vel[gidx]
        ref_bp = self.bank.body_pos_w[gidx].clone()
        ref_bq = self.bank.body_quat_w[gidx]
        # Translate reference XY to environment's spawn patch
        delta_xy = self.spawn_origin[:, :2] - self.ref_origin_xy
        ref_bp[:, :, 0:2] += delta_xy[:, None, :]
        # Lift reference Z by static terrain elevation ONLY when not using PartyMimic inferred boxes
        # (inferred boxes already sit on z=0 at exact real clip heights!)
        gz = self.terrain.sample_heights_bilinear(ref_bp[:, IDX_PELVIS, :2])
        gz = torch.where(self.env_has_inferred_terrain, torch.zeros_like(gz), gz)
        ref_bp[:, :, 2] += gz[:, None]
        return ref_q, ref_qd, ref_bp, ref_bq

    def sample_env_heights(self, world_xy: torch.Tensor) -> torch.Tensor:
        """Query combined terrain elevation ``max(static_arena_h, active_16_mocap_boxes_h)``.

        Supports ``world_xy`` of shape ``[N, 2]`` or ``[N, P, 2]``.
        """
        static_h = self.terrain.sample_heights_bilinear(world_xy)
        if not (self.active_box_top_z > -5.0).any():
            return static_h
        squeeze = world_xy.ndim == 2
        xy = world_xy.unsqueeze(1) if squeeze else world_xy  # [N, P, 2]
        # Box centers [N, 16, 2], halfsizes [1, 16, 2], top_z [N, 16]
        bxy = self.mocap_pos[:, :, :2].unsqueeze(1)               # [N, 1, 16, 2]
        bhs = self.mocap_box_hs[:, :2][None, None, :, :]          # [1, 1, 16, 2]
        btop = self.active_box_top_z.unsqueeze(1)                 # [N, 1, 16]
        inside = (xy.unsqueeze(2) - bxy).abs() <= bhs             # [N, P, 16, 2]
        hit = inside[..., 0] & inside[..., 1] & (btop > -5.0)     # [N, P, 16]
        box_h = torch.where(hit, btop, torch.full_like(btop, -10.0)).max(dim=-1).values
        if squeeze:
            box_h = box_h.squeeze(1)
        return torch.maximum(static_h, box_h)

    def scan_env_local_11x9(self, root_pos: torch.Tensor, root_yaw: torch.Tensor) -> torch.Tensor:
        """Heading-aligned 11x9 (99D) local height scan including per-world PartyMimic inferred boxes."""
        xs = torch.linspace(-0.5, 1.5, 11, device=self.device)
        ys = torch.linspace(-0.8, 0.8, 9, device=self.device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        lx = gx.reshape(1, 99)
        ly = gy.reshape(1, 99)
        cy = torch.cos(root_yaw).unsqueeze(-1)
        sy = torch.sin(root_yaw).unsqueeze(-1)
        wx = root_pos[:, 0:1] + cy * lx - sy * ly
        wy = root_pos[:, 1:2] + sy * lx + cy * ly
        h = self.sample_env_heights(torch.stack([wx, wy], dim=-1))
        return h - root_pos[:, 2:3]

    def _compute_proprio_99(self) -> torch.Tensor:
        q = self.qpos[:, self.j_qpos_idx]
        qd = self.qvel[:, self.j_qvel_idx]
        root_quat = self.xquat[:, self.pelvis_bid]
        omega_b = quat_apply_inv(root_quat, self.qvel[:, 3:6])
        g_b = quat_apply_inv(root_quat, self.gravity_w.expand(self.num_envs, 3))
        _, _, _, ref_bq = self._get_ref_kinematics(0)
        rel_q = quat_mul(quat_conj(root_quat), ref_bq[:, IDX_PELVIS])
        rel6d = quat_to_rot6d(rel_q)
        return torch.cat([q - self.default_q, qd, omega_b, g_b, self.prev_action, rel6d], dim=-1)  # 99D

    def _compute_err_bypass_32(
        self,
        body_pos_w: torch.Tensor,
        body_quat_w: torch.Tensor,
        ref_bp: torch.Tensor,
        ref_bq: torch.Tensor,
    ) -> torch.Tensor:
        """32D explicit bounded error bypass directly entering M3 Actor."""
        root_pos = body_pos_w[:, IDX_PELVIS]
        root_quat = body_quat_w[:, IDX_PELVIS]
        yaw = heading_yaw_from_quat(root_quat)
        q_yaw = quat_from_yaw(yaw)

        ee_ids = (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)
        rel_cur = body_pos_w[:, ee_ids] - root_pos[:, None, :]
        rel_ref = ref_bp[:, ee_ids] - ref_bp[:, IDX_PELVIS : IDX_PELVIS + 1]
        ee_pos_err = quat_apply_inv(q_yaw[:, None, :].expand(-1, 4, -1), rel_ref - rel_cur).reshape(-1, 12)
        ee_rot_err = so3_log_from_quats(body_quat_w[:, ee_ids], ref_bq[:, ee_ids]).reshape(-1, 12)
        head_rot_err = so3_log_from_quats(body_quat_w[:, IDX_TORSO], ref_bq[:, IDX_TORSO])  # 3D

        # Bounded global root error d_max * tanh(delta_rho / d_max) (4D: dx, dy, dz, dyaw)
        d_max = 2.0
        ref_yaw = heading_yaw_from_quat(ref_bq[:, IDX_PELVIS])
        dyaw = torch.atan2(torch.sin(ref_yaw - yaw), torch.cos(ref_yaw - yaw))
        dpos = ref_bp[:, IDX_PELVIS] - root_pos
        dpos_loc = quat_apply_inv(q_yaw, dpos)
        bounded_root = torch.cat(
            [d_max * torch.tanh(dpos_loc / d_max), torch.tanh(dyaw).unsqueeze(-1)], dim=-1
        )  # 4D
        global_bit = torch.ones((self.num_envs, 1), device=self.device)
        return torch.cat([ee_pos_err, ee_rot_err, head_rot_err, bounded_root, global_bit], dim=-1)  # 32D

    def _compute_wm_body_155(self, body_pos_w: torch.Tensor, body_quat_w: torch.Tensor) -> torch.Tensor:
        """Strictly local SE(2)-invariant 155D body physical state (NO world x^W, y^W, yaw^W)."""
        q = self.qpos[:, self.j_qpos_idx]
        qd = self.qvel[:, self.j_qvel_idx]
        root_pos = body_pos_w[:, IDX_PELVIS]
        root_quat = body_quat_w[:, IDX_PELVIS]
        yaw = heading_yaw_from_quat(root_quat)
        q_yaw = quat_from_yaw(yaw)

        q_loc = quat_mul(quat_conj(q_yaw), root_quat)
        root_rot6d = quat_to_rot6d(q_loc)
        root_lin_loc = quat_apply_inv(q_yaw, self.qvel[:, 0:3])
        root_ang_loc = quat_apply_inv(q_yaw, self.qvel[:, 3:6])

        rel_bp = quat_apply_inv(
            q_yaw[:, None, :].expand(-1, 14, -1), body_pos_w - root_pos[:, None, :]
        ).reshape(-1, 42)
        key_ids = (IDX_PELVIS, IDX_TORSO, IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)
        key_q_loc = quat_mul(quat_conj(q_yaw[:, None, :].expand(-1, 6, -1)), body_quat_w[:, key_ids])
        key_rot6d = quat_to_rot6d(key_q_loc).reshape(-1, 36)

        ground_z = self.terrain.sample_heights_bilinear(root_pos[:, :2])
        rel_root_z = (root_pos[:, 2] - ground_z).unsqueeze(-1)
        ee_z = body_pos_w[:, (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE), 2] - ground_z[:, None]
        mode_2 = torch.stack(
            [self.obj_present.float(), (self.bank.clip_skill_ids[self.clip_ids] == 4).float()], dim=-1
        )
        return torch.cat(
            [rel_root_z, root_rot6d, root_lin_loc, root_ang_loc, q, qd, rel_bp, key_rot6d, ee_z, mode_2],
            dim=-1,
        )  # 1+6+3+3+29+29+42+36+4+2 = 155D

    def get_observations(self) -> dict[str, torch.Tensor]:
        body_pos_w = self.xpos[:, self.body_ids]
        body_quat_w = self.xquat[:, self.body_ids]
        root_pos = body_pos_w[:, IDX_PELVIS]
        root_quat = body_quat_w[:, IDX_PELVIS]
        root_yaw = heading_yaw_from_quat(root_quat)

        ref_q, _, ref_bp, ref_bq = self._get_ref_kinematics(0)
        q_ref_skip = (ref_q - self.default_q) / self.action_scale.unsqueeze(0)

        # Interaction 27D
        if self.obj_bid >= 0:
            obj_pos = self.xpos[:, self.obj_bid]
            obj_quat = self.xquat[:, self.obj_bid]
            obj_lin = self.qvel[:, self.obj_qvel_adr : self.obj_qvel_adr + 3]
            obj_ang = self.qvel[:, self.obj_qvel_adr + 3 : self.obj_qvel_adr + 6]
        else:
            obj_pos = torch.zeros_like(root_pos)
            obj_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 4)
            obj_lin = torch.zeros_like(root_pos)
            obj_ang = torch.zeros_like(root_pos)

        s_inter = compute_s_inter_27(
            root_pos=root_pos,
            root_yaw=root_yaw,
            l_wrist_pos=body_pos_w[:, IDX_L_WRIST],
            r_wrist_pos=body_pos_w[:, IDX_R_WRIST],
            obj_pos=obj_pos,
            obj_quat_wxyz=obj_quat,
            obj_lin_vel=obj_lin,
            obj_ang_vel=obj_ang,
            obj_goal_pos=self.obj_goal_pos,
            obj_present=self.obj_present,
            box_half_size=self.obj_half_size,
        )

        # Terrain scan m_t (99D, includes per-world PartyMimic inferred boxes) + noisy LiDAR (103D)
        m_t = self.scan_env_local_11x9(root_pos, root_yaw)
        rho_anchor = torch.stack(
            [root_pos[:, 0], root_pos[:, 1], torch.cos(root_yaw), torch.sin(root_yaw)], dim=-1
        )
        if not self.eval_mode:
            lidar_m = m_t + torch.randn_like(m_t) * 0.01
            rho_noisy = rho_anchor + torch.randn_like(rho_anchor) * 0.01
        else:
            lidar_m = m_t
            rho_noisy = rho_anchor
        lidar_103 = torch.cat([lidar_m, rho_noisy], dim=-1)

        # True root velocity in yaw frame (3D)
        v_yaw = quat_apply_inv(quat_from_yaw(root_yaw), self.qvel[:, 0:3])

        # WM physical state (155 + 27 = 182D) & task state (187D)
        x_body_155 = self._compute_wm_body_155(body_pos_w, body_quat_w)
        x_wm_182 = torch.cat([x_body_155, s_inter], dim=-1)
        # Task state 187D: body_160 (insert rho 4D + global_bit 1D) + s_inter 27D
        x_task_187 = torch.cat(
            [
                x_body_155[:, :149],
                torch.zeros((self.num_envs, 4), device=self.device),
                x_body_155[:, 149:153],
                torch.zeros((self.num_envs, 1), device=self.device),
                x_body_155[:, 153:155],
                s_inter,
            ],
            dim=-1,
        )

        # Reference targets for LOGO:
        #   Env 1 (tau=0.01): sliding local (+1) and horizon (+H) target
        #   Env 2 (tau=1.00): static upright terminal goal frame of the recovery clip!
        x_ref_loc = self.bank.build_task_ref_187(self.clip_ids, self.clip_frames + 1)
        is_env2_cur = self.env_tau_cmd >= 0.5
        goal_frames = torch.where(
            is_env2_cur,
            (self.bank.clip_lengths[self.clip_ids] - 1).clamp_min(0),
            self.clip_frames + self.cfg.train.horizon_end,
        )
        x_ref_goal = self.bank.build_task_ref_187(self.clip_ids, goal_frames)

        # Wrist 30D supervision target for M7 readout head
        q_yaw = quat_from_yaw(root_yaw)
        lw_p = quat_apply_inv(q_yaw, body_pos_w[:, IDX_L_WRIST] - root_pos)
        rw_p = quat_apply_inv(q_yaw, body_pos_w[:, IDX_R_WRIST] - root_pos)
        lw_r = quat_to_rot6d(quat_mul(quat_conj(q_yaw), body_quat_w[:, IDX_L_WRIST]))
        rw_r = quat_to_rot6d(quat_mul(quat_conj(q_yaw), body_quat_w[:, IDX_R_WRIST]))
        lw_v = quat_apply_inv(q_yaw, self.cvel[:, self.lwrist_bid, 3:6])
        lw_w = quat_apply_inv(q_yaw, self.cvel[:, self.lwrist_bid, 0:3])
        rw_v = quat_apply_inv(q_yaw, self.cvel[:, self.rwrist_bid, 3:6])
        rw_w = quat_apply_inv(q_yaw, self.cvel[:, self.rwrist_bid, 0:3])
        wrist_30 = torch.cat([lw_p, rw_p, lw_r, rw_r, lw_v, lw_w, rw_v, rw_w], dim=-1)

        o_t = self.proprio_hist[:, -1]
        o_hist = self.proprio_hist.reshape(self.num_envs, -1)  # 990D
        g_b = o_t[:, 61:64]
        e_tilt = tilt_angle_from_gravity(g_b)
        e_err = self._compute_err_bypass_32(body_pos_w, body_quat_w, ref_bp, ref_bq)

        depth_8f = (
            self.depth_cam.get_stacked_8frames()
            if self.env_cfg.enable_realtime_depth
            else torch.ones(
                (self.num_envs, self.model_cfg.depth_frames, self.model_cfg.depth_height, self.model_cfg.depth_width),
                device=self.device,
            )
        )

        return {
            "o_t": o_t,
            "o_hist": o_hist,
            "s_inter": s_inter,
            "e_err": e_err,
            "e_tilt": e_tilt,
            "q_ref_skip": q_ref_skip,
            "lidar": lidar_103,
            "depth_8f": depth_8f,
            "depth_u8": self.depth_cam._latest_frame.clone(),
            "m_t": m_t,
            "v_sim": v_yaw,
            "xi": self.xi,
            "x_wm": x_wm_182,
            "x_task": x_task_187,
            "x_ref_loc": x_ref_loc,
            "x_ref_goal": x_ref_goal,
            "wrist_30": wrist_30,
            "rho": rho_anchor,
            "body_pos_w": body_pos_w,
            "body_quat_w": body_quat_w,
            "skill_ids": self.bank.clip_skill_ids[self.clip_ids],
            "clip_id": self.clip_ids.clone(),
            "clip_frame": self.clip_frames.clone(),
            "tau_cmd": self.env_tau_cmd.clone(),
        }

    def trigger_knockdown(self, env_ids: torch.Tensor, force_n: float | None = None) -> None:
        """Apply a controlled horizontal 2000N x 0.3s knockdown push on torso_link."""
        if env_ids.numel() == 0:
            return
        fmag = force_n if force_n is not None else self.env_cfg.knockdown_force_n
        angle = torch.rand(env_ids.numel(), device=self.device) * 2.0 * math.pi
        fvec = torch.stack(
            [fmag * torch.cos(angle), fmag * torch.sin(angle), torch.zeros_like(angle)], dim=-1
        )
        steps = max(1, int(round(self.env_cfg.knockdown_duration_s * self.env_cfg.control_hz)))
        self.knockdown_force_vec[env_ids] = fvec
        self.knockdown_steps_left[env_ids] = steps

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Advance 1 control step (50 Hz = 4x 200 Hz MuJoCo-Warp substeps) + real-time depth."""
        action = action.clamp(-6.0, 6.0)

        # Action lag FIFO buffer (1..4 substeps)
        self.lag_buffer = torch.roll(self.lag_buffer, shifts=1, dims=1)
        self.lag_buffer[:, 0] = action
        delayed_action = self.lag_buffer[torch.arange(self.num_envs, device=self.device), self.action_lag]

        q_target = self.default_q.unsqueeze(0) + delayed_action * self.action_scale.unsqueeze(0) + self.joint_bias

        # Schedule random 2000N knockdown perturbation in Phase 2 (or eval stress test)
        kd_active = self.knockdown_steps_left > 0
        if (
            (not self.eval_mode)
            and self.env_cfg.knockdown_enabled
            and (self.global_iter >= self.env_cfg.knockdown_start_iter)
        ):
            p_step = self.env_cfg.knockdown_prob_per_s * self.dt_ctrl
            trig = (torch.rand(self.num_envs, device=self.device) < p_step) & (~kd_active)
            if trig.any():
                self.trigger_knockdown(torch.nonzero(trig, as_tuple=False).squeeze(-1))
                kd_active = self.knockdown_steps_left > 0

        # Plan A Section 6.1: mask impact frame AND 2 following frames from M4 WM windows!
        impact_break = kd_active | (self.impact_cooldown > 0)
        self.impact_cooldown = (self.impact_cooldown - 1).clamp_min(0)
        if kd_active.any():
            self.impact_cooldown = torch.where(kd_active, torch.full_like(self.impact_cooldown, 2), self.impact_cooldown)

        # Apply external forces: knockdown push on torso + invisible wrist loads (0..2 kg)
        self.xfrc_applied.zero_()
        if kd_active.any():
            self.xfrc_applied[:, self.torso_bid, 0:3] = (
                self.knockdown_force_vec * kd_active.float()[:, None]
            )
            self.knockdown_steps_left = (self.knockdown_steps_left - 1).clamp_min(0)
        self.xfrc_applied[:, self.lwrist_bid, 2] = -9.81 * self.wrist_loads[:, 0]
        self.xfrc_applied[:, self.rwrist_bid, 2] = -9.81 * self.wrist_loads[:, 1]

        # Run 4x 200 Hz implicit PD physics substeps in MuJoCo-Warp
        q_target_clamped = torch.clamp(q_target, self.joint_lower.unsqueeze(0), self.joint_upper.unsqueeze(0))
        self.ctrl.copy_(q_target_clamped)
        with wp.ScopedDevice(self.wp_device):
            for _ in range(self.env_cfg.sim_substeps):
                # Keep inactive parked boxes stationary so they never freefall to extreme velocities
                if self.obj_qpos_adr >= 0 and (~self.obj_present).any():
                    inactive = ~self.obj_present
                    self.qpos[inactive, self.obj_qpos_adr + 2] = -10.0
                    self.qvel[inactive, self.obj_qvel_adr : self.obj_qvel_adr + 6] = 0.0
                mjw.step(self.m_wp, self.d_wp)
            wp.synchronize_device(self.wp_device)

        # Render real-time 8x18x32 depth frame after physics step
        if self.env_cfg.enable_realtime_depth:
            self.depth_cam.render_step(
                self.m_wp,
                self.d_wp,
                self.xpos[:, self.torso_bid],
                self.xquat[:, self.torso_bid],
                force=False,
                add_noise=not self.eval_mode,
            )

        # Advance clip frame & episode counter
        self.ep_step += 1
        max_clip_f = (self.bank.clip_lengths[self.clip_ids] - 1).clamp_min(0)
        self.clip_frames = torch.minimum(self.clip_frames + 1, max_clip_f)

        # Extreme-only termination (NaN / severe numerical blowup / out-of-arena)
        # Ordinary falls DO NOT terminate (supports full lying -> standup -> resume BPTT!)
        bad_num = (
            (~torch.isfinite(self.qpos).all(dim=-1))
            | (~torch.isfinite(self.qvel).all(dim=-1))
            | (~torch.isfinite(self.xpos[:, self.body_ids]).all(dim=(-2, -1)))
            | (self.qvel.abs().max(dim=-1).values > 250.0)
        )
        if bad_num.any():
            # Sanitize exploding worlds immediately so neither observations nor rewards contain NaN
            self.qpos[bad_num] = 0.0
            self.qpos[bad_num, 2] = 0.80
            self.qpos[bad_num, 3] = 1.0
            self.qvel[bad_num] = 0.0
            self.xpos[bad_num] = 0.0
            self.xquat[bad_num] = 0.0
            self.xquat[bad_num, :, 0] = 1.0
            self.cvel[bad_num] = 0.0

        # Compute MB tracking reward & 6-dim AUX safety reward
        body_pos_w = self.xpos[:, self.body_ids]
        body_quat_w = self.xquat[:, self.body_ids]
        body_lin_w = self.cvel[:, self.body_ids, 3:6]
        ref_q, ref_qd, ref_bp, ref_bq = self._get_ref_kinematics(0)

        obj_pos = self.xpos[:, self.obj_bid] if self.obj_bid >= 0 else torch.zeros_like(body_pos_w[:, 0])
        r_mb = compute_mb_reward(
            joint_pos=self.qpos[:, self.j_qpos_idx],
            joint_vel=self.qvel[:, self.j_qvel_idx],
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
            ref_joint_pos=ref_q,
            ref_joint_vel=ref_qd,
            ref_body_pos_w=ref_bp,
            ref_body_quat_w=ref_bq,
            obj_present=self.obj_present,
            obj_pos=obj_pos,
            obj_goal_pos=self.obj_goal_pos,
            l_wrist_pos=body_pos_w[:, IDX_L_WRIST],
            r_wrist_pos=body_pos_w[:, IDX_R_WRIST],
        )

        # Foot ground elevation & local edge gradient for c_slip & c_stumble (includes inferred boxes)
        lf_xy = body_pos_w[:, IDX_L_ANKLE, :2]
        rf_xy = body_pos_w[:, IDX_R_ANKLE, :2]
        gz_l = self.sample_env_heights(lf_xy)
        gz_r = self.sample_env_heights(rf_xy)
        dx_off = torch.tensor([0.12, 0.0], device=self.device)
        grad_l = (self.sample_env_heights(lf_xy + dx_off) - gz_l).abs()
        grad_r = (self.sample_env_heights(rf_xy + dx_off) - gz_r).abs()

        r_aux, aux_terms = compute_aux_safety_reward(
            action=action,
            prev_action=self.prev_action,
            joint_pos=self.qpos[:, self.j_qpos_idx],
            joint_lower=self.joint_lower,
            joint_upper=self.joint_upper,
            torso_lin_vel=self.cvel[:, self.torso_bid, 3:6],
            body_pos_w=body_pos_w,
            body_lin_vel_w=body_lin_w,
            ground_z_feet=torch.stack([gz_l, gz_r], dim=-1),
            terrain_grad_feet=torch.stack([grad_l, grad_r], dim=-1),
        )

        r_mb = torch.nan_to_num(r_mb, nan=0.0, posinf=0.0, neginf=0.0)
        r_aux = torch.nan_to_num(r_aux, nan=-10.0, posinf=0.0, neginf=-20.0)
        r_mb = torch.where(bad_num, torch.zeros_like(r_mb), r_mb)

        pelvis_z = body_pos_w[:, IDX_PELVIS, 2]
        out_of_bounds = (pelvis_z < -0.5) | (pelvis_z > 6.0)
        extreme_done = bad_num | out_of_bounds
        g_b = quat_apply_inv(body_quat_w[:, IDX_PELVIS], self.gravity_w.expand(self.num_envs, 3))
        pelvis_tilt = tilt_angle_from_gravity(g_b)
        pelvis_gz = self.sample_env_heights(body_pos_w[:, IDX_PELVIS, :2])
        is_fallen = (pelvis_tilt > 1.05) | ((pelvis_z - pelvis_gz) < 0.35)
        if not self.env_cfg.disable_fall_termination:
            extreme_done = extreme_done | is_fallen

        # Phase-1 Balance Curriculum: reset fallen/squatting non-recovery envs during Phase 1 so replay buffer is
        # 85%+ active upright balance transitions instead of dead-floor lying or crouching!
        # Uses relative standing height (pelvis_z < 0.60 * ref_rel_z) to block crouch/sit hacking, while relaxing
        # carry (skill_id==3) for bent-over box pickup and flip (skill_id==1) for intentional mid-air inversion!
        phase1_fall_reset = torch.zeros_like(extreme_done)
        if (not self.eval_mode) and (self.global_iter < self.env_cfg.knockdown_start_iter):
            skill_ids_cur = self.bank.clip_skill_ids[self.clip_ids]
            is_recovery_clip = skill_ids_cur == 4
            is_carry_clip = skill_ids_cur == 3
            is_flip_clip = skill_ids_cur == 1
            ref_g_b = quat_apply_inv(ref_bq[:, IDX_PELVIS], self.gravity_w.expand(self.num_envs, 3))
            ref_tilt = tilt_angle_from_gravity(ref_g_b)
            eff_tilt = torch.where(is_flip_clip, torch.relu(pelvis_tilt - ref_tilt), pelvis_tilt)
            ref_rel_z = (ref_bp[:, IDX_PELVIS, 2] - pelvis_gz).clamp(0.35, 1.50)
            stand_z_thresh = torch.maximum(0.60 * ref_rel_z, torch.full_like(pelvis_z, 0.35))
            tilt_thresh = torch.where(is_carry_clip, torch.full_like(pelvis_tilt, 1.30), torch.full_like(pelvis_tilt, 1.05))
            z_thresh = torch.where(is_carry_clip, torch.full_like(pelvis_z, 0.28), stand_z_thresh)
            is_fallen_p1 = (eff_tilt > tilt_thresh) | ((pelvis_z - pelvis_gz) < z_thresh)
            phase1_fall_reset = is_fallen_p1 & (~is_recovery_clip) & (self.ep_step >= 12)

        time_out = self.ep_step >= self.max_ep_steps
        reset_mask = extreme_done | phase1_fall_reset | time_out

        # Update proprio history before returning next obs
        self.prev_action.copy_(action)
        cur_p99 = self._compute_proprio_99()
        self.proprio_hist = torch.roll(self.proprio_hist, shifts=-1, dims=1)
        self.proprio_hist[:, -1] = cur_p99

        # Update per-clip Return-Based Reset EMA & 5-Height-Bin recovery EMA before resetting
        self.ep_ret_sum += r_mb
        is_up_now = (pelvis_tilt < 0.50) & ((pelvis_z - pelvis_gz) > 0.56)
        self.ep_up_steps += is_up_now.float()
        if (not self.eval_mode) and reset_mask.any():
            if self.cfg.train.plan_a_use_return_reset:
                fin_e1 = reset_mask & (self.env_tau_cmd < 0.5) & (self.ep_step >= 10)
                if fin_e1.any():
                    fin_idx = torch.nonzero(fin_e1, as_tuple=False).squeeze(-1)
                    fin_cids = self.clip_ids[fin_idx]
                    fin_mean_r = (self.ep_ret_sum[fin_idx] / self.ep_step[fin_idx].float().clamp_min(1.0)).clamp(0.0, 1.0)
                    c_sum = torch.zeros_like(self.clip_ret_ema)
                    c_cnt = torch.zeros_like(self.clip_ret_ema)
                    c_sum.index_add_(0, fin_cids, fin_mean_r)
                    c_cnt.index_add_(0, fin_cids, torch.ones_like(fin_mean_r))
                    upd = c_cnt > 0
                    c_avg = c_sum[upd] / c_cnt[upd]
                    self.clip_ret_ema[upd] = 0.90 * self.clip_ret_ema[upd] + 0.10 * c_avg
                    self.clip_hard_mass[upd] = 0.95 * self.clip_hard_mass[upd] + 0.05 * (1.0 - c_avg).clamp(0.05, 1.0)
            if self.env_cfg.use_frame_bin_rsi:
                fin_rec = reset_mask & (self.env_rec_bin >= 0) & (self.ep_step >= 15)
                if fin_rec.any():
                    f_idx = torch.nonzero(fin_rec, as_tuple=False).squeeze(-1)
                    f_bins = self.env_rec_bin[f_idx]
                    # Score combines terminal standing success (0.7) + upright fraction (0.3)
                    up_frac = (self.ep_up_steps[f_idx] / self.ep_step[f_idx].float().clamp_min(1.0)).clamp(0.0, 1.0)
                    rec_score = 0.70 * is_up_now[f_idx].float() + 0.30 * up_frac
                    b_sum = torch.zeros_like(self.rec_bin_ret_ema)
                    b_cnt = torch.zeros_like(self.rec_bin_ret_ema)
                    b_sum.index_add_(0, f_bins, rec_score)
                    b_cnt.index_add_(0, f_bins, torch.ones_like(rec_score))
                    b_upd = b_cnt > 0
                    self.rec_bin_ret_ema[b_upd] = 0.92 * self.rec_bin_ret_ema[b_upd] + 0.08 * (b_sum[b_upd] / b_cnt[b_upd])

        # Capture post-step obs BEFORE resetting done envs (for accurate replay next_obs)
        next_obs_pre_reset = self.get_observations()
        if reset_mask.any():
            self.reset(torch.nonzero(reset_mask, as_tuple=False).squeeze(-1))

        info = {
            "r_aux": r_aux,
            "extreme_done": extreme_done.float(),
            "fall_done": (extreme_done | phase1_fall_reset).float(),
            "time_out": time_out.float(),
            "impact_break": (impact_break | reset_mask).float(),
            "aux_terms": aux_terms,
            "next_obs_pre_reset": next_obs_pre_reset,
        }
        return self.get_observations(), r_mb, reset_mask.float(), info
