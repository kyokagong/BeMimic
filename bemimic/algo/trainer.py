"""Single-loop zero-start BeMimic trainer supporting both 1-GPU and 2x RTX 4090 --pipeline mode.

In ``pipeline2gpu`` mode:
  - GPU 0 (sim_gpu): MuJoCo-Warp G1 env + 3D terrains + boxes + real-time 8x18x32 depth + deploy shadow (M1/M2/M3_ema)
  - GPU 1 (train_gpu): GPUReplayBuffer + full M1..M10 + ThreeWayEMA + Muon/FlatAdam + H=16 BPTT updates
  - A background collector thread runs GPU 0 rollout collection in parallel with GPU 1 gradient updates,
    achieving true dual-GPU overlap and keeping each 4090 well under 14 GB VRAM.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
from pathlib import Path
import time
from typing import Any

import torch

from bemimic.algo.ema import ThreeWayEMA
from bemimic.algo.objectives import (
    compute_actor_plan_c_env_loss,
    compute_actor_step0_loss,
    compute_cpr_and_aux_losses,
    compute_perception_distill_loss,
    compute_repr_and_bfm_loss,
    compute_wm_loss,
)
from bemimic.algo.optimizers import build_optimizers, clip_grad_double, update_cosine_lrs
from bemimic.algo.pcgrad import EMAGradNormPCGrad
from bemimic.algo.plan_a import (
    compute_plan_a_actor_steve_loss,
    compute_plan_a_hadamard_td_loss,
    compute_plan_a_m2_loss,
    compute_plan_a_turbo_actor_loss,
    compute_plan_a_turbo_nstep_td_loss,
    compute_plan_a_wm_member_loss,
)
from bemimic.algo.replay import GPUReplayBuffer
from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import ActionConditionedHadamardQSuccessor, BeMimicSystem, WorldModelEnsemble
from bemimic.utils.running_stats import RunningMeanStd, ScalarGuardEMA


def _set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


class BeMimicTrainer:
    """Zero-stage single-loop trainer aligning with docs/design/index.html Section 6."""

    def __init__(self, cfg: BeMimicConfig) -> None:
        self.cfg = cfg
        self.run_dir = Path(cfg.train.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_json(self.run_dir / "config.json")

        torch.manual_seed(cfg.train.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.train.seed)

        n_gpus = torch.cuda.device_count()
        if cfg.train.mode == "pipeline2gpu" and n_gpus >= 2:
            self.sim_device = torch.device(f"cuda:{cfg.train.sim_gpu}")
            self.train_device = torch.device(f"cuda:{cfg.train.train_gpu}")
            self.is_pipeline = True
        elif n_gpus >= 1:
            self.sim_device = torch.device(f"cuda:{cfg.train.sim_gpu if cfg.train.sim_gpu < n_gpus else 0}")
            self.train_device = self.sim_device
            self.is_pipeline = False
        else:
            self.sim_device = torch.device("cpu")
            self.train_device = torch.device("cpu")
            self.is_pipeline = False

        # Load motion banks: sim bank on sim_device, expert CPR bank on train_device
        manifest_path = Path(cfg.data.dataset_root) / "manifest.json"
        self.sim_bank = G1MotionBank(manifest_path, split="train", device=self.sim_device, seed=cfg.train.seed)
        self.train_bank = (
            self.sim_bank
            if self.sim_device == self.train_device
            else G1MotionBank(manifest_path, split="train", device=self.train_device, seed=cfg.train.seed + 1)
        )

        # Build GPU MuJoCo-Warp environment on sim_device
        self.env = G1WarpEnv(cfg, self.sim_bank, device=self.sim_device, num_envs=cfg.env.num_envs, eval_mode=False)

        # Build full M1-M10 system + Three-Way EMA + optimizers on train_device
        self.system = BeMimicSystem(cfg.model).to(self.train_device)
        self._m2_frozen: bool = False
        if cfg.train.plan_a_m2_pretrained_path:
            p_m2 = Path(cfg.train.plan_a_m2_pretrained_path)
            if not p_m2.exists():
                raise FileNotFoundError(f"Pretrained Sobolev M2 checkpoint not found: {p_m2}")
            m2_payload = torch.load(p_m2, map_location=self.train_device, weights_only=False)
            m2_sd = m2_payload["m2_task"] if isinstance(m2_payload, dict) and "m2_task" in m2_payload else m2_payload
            self.system.m2_task.load_state_dict(m2_sd)
            self._m2_frozen = bool(cfg.train.plan_a_m2_freeze_online)
            if self._m2_frozen:
                _set_requires_grad(self.system.m2_task, False)
            print(
                f"Loaded Phase-0 C1 Sobolev M2 from {p_m2} (frozen_online={self._m2_frozen})",
                flush=True,
            )
        self.ema = ThreeWayEMA(self.system, cfg.optim).to(self.train_device)
        self.opts = build_optimizers(self.system, cfg.optim)

        # Deploy collector replica on sim_device when using 2-GPU pipeline
        if self.is_pipeline:
            self.col_m1 = copy.deepcopy(self.system.m1_perc).to(self.sim_device).eval()
            self.col_m2 = copy.deepcopy(self.system.m2_task).to(self.sim_device).eval()
            self.col_m3 = copy.deepcopy(self.system.m3_actor).to(self.sim_device).eval()
            for m in (self.col_m1, self.col_m2, self.col_m3):
                _set_requires_grad(m, False)
        else:
            self.col_m1 = self.system.m1_perc
            self.col_m2 = self.system.m2_task
            self.col_m3 = self.system.m3_actor

        # GPU Replay Buffer + running stats + zero-sync guards on train_device
        self.replay = GPUReplayBuffer(cfg, num_envs=cfg.env.num_envs, device=self.train_device)
        self.rms_mb = RunningMeanStd().to(self.train_device)
        self.rms_bfm = RunningMeanStd().to(self.train_device)
        self.wm_guard = ScalarGuardEMA(mult=cfg.optim.wm_guard_mult).to(self.train_device)
        n_wm = len(self.system.m4_wm) if isinstance(self.system.m4_wm, WorldModelEnsemble) else 1
        self.wm_guards = [ScalarGuardEMA(mult=cfg.optim.wm_guard_mult).to(self.train_device) for _ in range(n_wm)]
        self.v_guard = ScalarGuardEMA(mult=cfg.optim.v_guard_mult).to(self.train_device)
        self._last_cos_g0_gH: float = 0.0
        self.pcgrad = EMAGradNormPCGrad(
            num_groups=2,
            ema_decay=cfg.train.plan_c_pcgrad_ema_decay,
            min_norm=cfg.train.plan_c_pcgrad_min_norm,
            group_weights=[cfg.train.plan_c_env1_weight, cfg.train.plan_c_env2_weight],
        )

        self.step_idx = 0
        self.total_env_steps = 0
        self._r_mb_ema: float | None = None
        self._best_r_mb_ema: float = -1.0e9
        self._last_best_save_step: int = -1000
        self._last_obs = self.env.get_observations()
        self._metrics_path = self.run_dir / "metrics.jsonl"

    @torch.no_grad()
    def _sync_collector_weights(self, use_ema_actor: bool) -> None:
        if not self.is_pipeline:
            return
        src_m1 = self.ema.m1_perc_ema if use_ema_actor else self.system.m1_perc
        src_m3 = self.ema.m3_actor_ema if use_ema_actor else self.system.m3_actor
        for dst, src in (
            (self.col_m1, src_m1),
            (self.col_m2, self.system.m2_task),
            (self.col_m3, src_m3),
        ):
            for dp, sp in zip(dst.parameters(), src.parameters()):
                dp.copy_(sp.to(self.sim_device, non_blocking=True))
            for db, sb in zip(dst.buffers(), src.buffers()):
                db.copy_(sb.to(self.sim_device, non_blocking=True))

    @torch.no_grad()
    def collect_rollout_chunk(self, step: int) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Collect ``collect_horizon`` deterministic 50 Hz steps using M1(Depth+LiDAR)+M2+M3."""
        self.env.set_training_progress(step, self.cfg.train.total_iters)
        H_c = self.cfg.train.collect_horizon
        use_ema = step >= self.cfg.train.actor_ema_collect_after
        if not self.is_pipeline:
            m1 = self.ema.m1_perc_ema if use_ema else self.system.m1_perc
            m2 = self.system.m2_task
            m3 = self.ema.m3_actor_ema if use_ema else self.system.m3_actor
        else:
            m1, m2, m3 = self.col_m1, self.col_m2, self.col_m3

        m1.eval()
        m2.eval()
        m3.eval()

        obs = self._last_obs
        N = self.env.num_envs
        dev = self.sim_device
        dt_store = torch.bfloat16 if (self.cfg.train.use_bf16 and dev.type == "cuda") else torch.float32
        m = self.cfg.model

        # Preallocate rollout chunk on sim_device
        chunk: dict[str, torch.Tensor] = {
            "x_wm": torch.empty((H_c, N, m.wm_state_dim), dtype=dt_store, device=dev),
            "x_wm_next": torch.empty((H_c, N, m.wm_state_dim), dtype=dt_store, device=dev),
            "x_task": torch.empty((H_c, N, m.task_ref_dim), dtype=dt_store, device=dev),
            "x_task_next": torch.empty((H_c, N, m.task_ref_dim), dtype=dt_store, device=dev),
            "x_ref_loc": torch.empty((H_c, N, m.task_ref_dim), dtype=dt_store, device=dev),
            "x_ref_goal": torch.empty((H_c, N, m.task_ref_dim), dtype=dt_store, device=dev),
            "o_t": torch.empty((H_c, N, m.proprio_step_dim), dtype=dt_store, device=dev),
            "e_err": torch.empty((H_c, N, m.err_bypass_dim), dtype=dt_store, device=dev),
            "e_tilt": torch.empty((H_c, N), dtype=dt_store, device=dev),
            "q_ref_skip": torch.empty((H_c, N, m.num_joints), dtype=dt_store, device=dev),
            "action": torch.empty((H_c, N, m.num_joints), dtype=dt_store, device=dev),
            "prev_action": torch.empty((H_c, N, m.num_joints), dtype=dt_store, device=dev),
            "m_t": torch.empty((H_c, N, m.height_grid_dim), dtype=dt_store, device=dev),
            "m_next": torch.empty((H_c, N, m.height_grid_dim), dtype=dt_store, device=dev),
            "lidar": torch.empty((H_c, N, m.lidar_dim), dtype=dt_store, device=dev),
            "v_sim": torch.empty((H_c, N, 3), dtype=dt_store, device=dev),
            "v_next": torch.empty((H_c, N, 3), dtype=dt_store, device=dev),
            "xi": torch.empty((H_c, N, m.phys_ctx_dim), dtype=dt_store, device=dev),
            "wrist_30": torch.empty((H_c, N, 30), dtype=dt_store, device=dev),
            "rho": torch.empty((H_c, N, 4), dtype=dt_store, device=dev),
            "r_mb": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "r_aux": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "extreme_done": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "fall_done": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "impact_break": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "clip_id": torch.empty((H_c, N), dtype=torch.int32, device=dev),
            "clip_frame": torch.empty((H_c, N), dtype=torch.int32, device=dev),
            "tau_cmd": torch.empty((H_c, N), dtype=torch.float32, device=dev),
            "depth_u8": torch.empty((H_c, N, m.depth_height, m.depth_width), dtype=torch.uint8, device=dev),
        }

        mb_sum = 0.0
        aux_sum = 0.0
        done_sum = 0.0
        amp_enabled = self.cfg.train.use_bf16 and dev.type == "cuda"

        # Annealed Gaussian exploration noise so M4 WM & M9/M10 critics identify true action Jacobians d(x_next)/da
        from bemimic.algo.objectives import cosine_anneal
        expl_std = cosine_anneal(
            step, self.cfg.train.total_iters, self.cfg.train.expl_std_start, self.cfg.train.expl_std_end
        )

        for k in range(H_c):
            prev_act = self.env.prev_action.clone()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                h_env, v_hat, z_tilde = m1(obs["depth_8f"], obs["lidar"], obs["o_t"], obs["s_inter"], 0.0)
                z_loc_raw = m2(obs["x_ref_loc"])
                z_gol = m2(obs["x_ref_goal"])
                # Match BPTT contract: Env 2 (tau_cmd >= 0.5) targets static standing goal on BOTH m_loc and m_gol!
                z_loc = torch.where((obs["tau_cmd"] >= 0.5).unsqueeze(-1), z_gol, z_loc_raw)
                m_loc, m_gol = m2.compute_logo_pair(z_tilde, z_loc, z_gol, use_logo=m.use_logo)
                action = m3(
                    o_hist=obs["o_hist"],
                    h_env=h_env,
                    v_hat=v_hat,
                    s_inter=obs["s_inter"],
                    o_t=obs["o_t"],
                    m_local=m_loc,
                    m_goal=m_gol,
                    e_err=obs["e_err"],
                    e_tilt=obs["e_tilt"],
                    q_ref_skip=obs["q_ref_skip"],
                    tau_cmd=obs["tau_cmd"].unsqueeze(-1),
                ).float()
            if expl_std > 0.0:
                action = (action + torch.randn_like(action) * expl_std).clamp(-6.0, 6.0)

            next_obs, r_mb, _, info = self.env.step(action)
            nxt_pre = info["next_obs_pre_reset"]

            chunk["x_wm"][k] = obs["x_wm"].to(dt_store)
            chunk["x_wm_next"][k] = nxt_pre["x_wm"].to(dt_store)
            chunk["x_task"][k] = obs["x_task"].to(dt_store)
            chunk["x_task_next"][k] = nxt_pre["x_task"].to(dt_store)
            chunk["x_ref_loc"][k] = obs["x_ref_loc"].to(dt_store)
            chunk["x_ref_goal"][k] = obs["x_ref_goal"].to(dt_store)
            chunk["o_t"][k] = obs["o_t"].to(dt_store)
            chunk["e_err"][k] = obs["e_err"].to(dt_store)
            chunk["e_tilt"][k] = obs["e_tilt"].to(dt_store)
            chunk["q_ref_skip"][k] = obs["q_ref_skip"].to(dt_store)
            chunk["action"][k] = action.to(dt_store)
            chunk["prev_action"][k] = prev_act.to(dt_store)
            chunk["m_t"][k] = obs["m_t"].to(dt_store)
            chunk["m_next"][k] = nxt_pre["m_t"].to(dt_store)
            chunk["lidar"][k] = obs["lidar"].to(dt_store)
            chunk["v_sim"][k] = obs["v_sim"].to(dt_store)
            chunk["v_next"][k] = nxt_pre["v_sim"].to(dt_store)
            chunk["xi"][k] = obs["xi"].to(dt_store)
            chunk["wrist_30"][k] = obs["wrist_30"].to(dt_store)
            chunk["rho"][k] = obs["rho"].to(dt_store)
            chunk["r_mb"][k] = r_mb
            chunk["r_aux"][k] = info["r_aux"]
            chunk["extreme_done"][k] = info["extreme_done"]
            chunk["fall_done"][k] = info.get("fall_done", info["extreme_done"])
            chunk["impact_break"][k] = info["impact_break"]
            chunk["clip_id"][k] = obs["clip_id"].to(torch.int32)
            chunk["clip_frame"][k] = obs["clip_frame"].to(torch.int32)
            chunk["tau_cmd"][k] = obs["tau_cmd"]
            chunk["depth_u8"][k] = obs["depth_u8"]

            mb_sum += float(r_mb.mean().item())
            aux_sum += float(info["r_aux"].mean().item())
            done_sum += float(info["extreme_done"].mean().item())
            obs = next_obs

        self._last_obs = obs
        col_stats = {
            "env_r_mb": mb_sum / H_c,
            "env_r_aux": aux_sum / H_c,
            "env_extreme_done": done_sum / H_c,
            "curriculum": self.env.curriculum_level,
        }
        if hasattr(self.env, "rec_bin_ret_ema"):
            for bi in range(min(5, int(self.env.rec_bin_ret_ema.numel()))):
                col_stats[f"rec_bin/b{bi}"] = round(float(self.env.rec_bin_ret_ema[bi].item()), 4)
        return chunk, col_stats

    def train_one_update(self, step: int) -> dict[str, float]:
        """Execute Steps 2-5 of the single-loop BeMimic recipe on train_device."""
        tr = self.cfg.train
        amp_enabled = tr.use_bf16 and self.train_device.type == "cuda"
        metrics: dict[str, float] = {}

        self.system.train()
        if self._m2_frozen:
            self.system.m2_task.eval()
        lr_m = update_cosine_lrs(
            self.opts,
            step,
            tr.total_iters,
            self.cfg.optim,
            wm_only_iters=tr.wm_only_iters if tr.use_plan_a else 0,
            m2_frozen=self._m2_frozen,
        )
        metrics.update(lr_m)

        if tr.use_plan_a:
            return self._train_one_update_plan_a(step, amp_enabled, metrics)

        # --- Legacy / Plan C path ---
        # --- Step 2: Update M4 Semi-Implicit World Model (wm_updates_per_iter x wm_batch_size, Muon, k=8 clean windows) ---
        wm_opt = self.opts["wm"] if "wm" in self.opts else self.opts["wm_0"]
        wm_m: dict[str, float] = {}
        for _ in range(tr.wm_updates_per_iter):
            win = self.replay.sample_clean_windows(tr.wm_batch_size, k=tr.wm_window_k, mirror_prob=self.cfg.data.mirror_prob)
            wm_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_wm, wm_m = compute_wm_loss(self.system, win)
            wm_ok = self.wm_guard.check_and_update(loss_wm)
            if wm_ok.item() > 0.5:
                loss_wm.backward()
                clip_grad_double(self.system.m4_wm.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
                wm_opt.step()
        metrics.update(wm_m)
        metrics["wm_skipped"] = float(self.wm_guard.skipped.item())

        # --- Step 3a: Update M2 Task Encoder + M5 Priv + M6 BFM Successor + M7 Readout (v_guard=5) ---
        b = self.replay.sample_transitions(tr.bfm_batch_size)
        # Keep M3 Actor running proprio normalizer calibrated from Step-0 (including during wm_only_iters!)
        self.system.m3_actor.update_obs_norm(b["o_t"])
        if step <= tr.wm_only_iters:
            self.ema.m3_actor_ema.obs_mean.copy_(self.system.m3_actor.obs_mean)
            self.ema.m3_actor_ema.obs_std.copy_(self.system.m3_actor.obs_std)
            self.ema.m3_actor_ema.obs_norm_count.copy_(self.system.m3_actor.obs_norm_count)
        _set_requires_grad(self.system.m4_wm, False)
        self.opts["task"].zero_grad(set_to_none=True)
        self.opts["bfm"].zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            loss_repr, loss_s_det, repr_m = compute_repr_and_bfm_loss(
                self.system, self.ema, b, self.cfg, step, motion_bank=self.train_bank
            )
        v_ok = self.v_guard.check_and_update(loss_s_det)
        if v_ok.item() > 0.5:
            loss_repr.backward()
            clip_grad_double(self.system.m2_task.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
            clip_grad_double(
                list(self.system.m5_priv.parameters())
                + list(self.system.m6_succ.parameters())
                + list(self.system.m7_readout.parameters()),
                self.cfg.optim.grad_clip_norm,
                self.cfg.optim.grad_clip_elem,
            )
            self.opts["task"].step()
            self.opts["bfm"].step()
            self.ema.update_bfm_target(self.system)
        _set_requires_grad(self.system.m4_wm, True)
        metrics.update(repr_m)
        metrics["v_skipped"] = float(self.v_guard.skipped.item())

        # --- Step 3b: Update M8 CPR Discriminator (WGAN-GP) + M9 Q_CPR + M10 Q_AUX ---
        b_cpr = self.replay.sample_transitions(min(tr.bfm_batch_size, 1024))
        exp_b = self.train_bank.sample_cpr_expert_batch(b_cpr["x_wm"].shape[0])
        self.opts["disc"].zero_grad(set_to_none=True)
        self.opts["critics"].zero_grad(set_to_none=True)
        # WGAN-GP needs fp32 autograd stability
        loss_disc, loss_critics, cpr_m = compute_cpr_and_aux_losses(self.system, self.ema, b_cpr, exp_b, self.cfg)
        loss_disc.backward()
        clip_grad_double(self.system.m8_disc.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
        self.opts["disc"].step()

        loss_critics.backward()
        clip_grad_double(
            list(self.system.m9_q_cpr.parameters()) + list(self.system.m10_q_aux.parameters()),
            self.cfg.optim.grad_clip_norm,
            self.cfg.optim.grad_clip_elem,
        )
        self.opts["critics"].step()
        self.ema.update_critics_target(self.system)
        metrics.update(cpr_m)

        # --- Step 4: Freeze M1/M2/M4/M5/M6/M9/M10 -> Actor BPTT (Plan C Dual-Env PCGrad or legacy Step-0) ---
        if step > tr.wm_only_iters:
            frozen_mods = (
                self.system.m1_perc,
                self.system.m2_task,
                self.system.m4_wm,
                self.system.m5_priv,
                self.system.m6_succ,
                self.system.m9_q_cpr,
                self.system.m10_q_aux,
            )
            for mod in frozen_mods:
                _set_requires_grad(mod, False)

            if tr.use_plan_c:
                b_half = max(32, tr.actor_batch_size // 2)
                b_env1 = self.replay.sample_env_transitions(b_half, is_recovery_env=False, include_perception=True)
                b_env2 = self.replay.sample_env_transitions(b_half, is_recovery_env=True, include_perception=True)
                self.opts["actor"].zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    L_env1, m_e1 = compute_actor_plan_c_env_loss(
                        self.system, self.ema, b_env1, self.cfg, step,
                        is_recovery_env=False, motion_bank=self.train_bank,
                    )
                    L_env2, m_e2 = compute_actor_plan_c_env_loss(
                        self.system, self.ema, b_env2, self.cfg, step,
                        is_recovery_env=True, motion_bank=self.train_bank,
                    )
                actor_params = [p for p in self.system.m3_actor.parameters() if p.requires_grad]
                diag = self.pcgrad.backward_and_merge(
                    [L_env1, L_env2],
                    actor_params,
                    clip_norm=self.cfg.optim.grad_clip_norm,
                    clip_elem=self.cfg.optim.grad_clip_elem,
                    shared_graph=False,
                )
                self.opts["actor"].step()
                self.ema.update_actor(self.system)
                metrics.update({
                    "loss_pi": float(0.5 * (L_env1.detach() + L_env2.detach())),
                    "J_mb": 0.5 * (m_e1["J_mb"] + m_e2["J_mb"]),
                    "J_bfm": 0.5 * (m_e1["J_dphi"] + m_e2["J_dphi"]),
                    "env1_J_mb": m_e1["J_mb"],
                    "env2_J_mb": m_e2["J_mb"],
                    "env1_J_dphi": m_e1["J_dphi"],
                    "env2_J_dphi": m_e2["J_dphi"],
                    "c_hat_end": m_e1["c_hat_end"],
                    "q_cpr": 0.5 * (m_e1["q_cpr"] + m_e2["q_cpr"]),
                    "q_aux": 0.5 * (m_e1["q_aux"] + m_e2["q_aux"]),
                    "H_eff": m_e1["H_eff"],
                    "a_bfm": tr.plan_c_beta_bfm,
                    "diag/delta_phi_std_env1": m_e1["delta_phi_std"],
                    "diag/delta_phi_std_env2": m_e2["delta_phi_std"],
                    **diag,
                })
            else:
                b_act = self.replay.sample_transitions(tr.actor_batch_size, include_perception=True)
                self.opts["actor"].zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    loss_pi, act_m = compute_actor_step0_loss(
                        self.system, b_act, self.cfg, step, self.rms_mb, self.rms_bfm,
                        motion_bank=self.train_bank,
                    )
                loss_pi.backward()
                clip_grad_double(self.system.m3_actor.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
                self.opts["actor"].step()
                self.ema.update_actor(self.system)
                metrics.update(act_m)

            for mod in frozen_mods:
                _set_requires_grad(mod, True)
        else:
            metrics.update({
                "loss_pi": 0.0, "J_mb": 0.0, "J_bfm": 0.0, "v_H": 0.0, "c_hat_end": 0.0,
                "q_cpr": 0.0, "q_aux": 0.0, "H_eff": 0.0, "a_bfm": 0.0,
                "diag/cos_g0_g1": 0.0, "diag/pcgrad_triggered": 0.0, "diag/raw_norm_ratio": 1.0,
                "diag/delta_phi_std_env1": 0.0, "diag/delta_phi_std_env2": 0.0,
            })

        # --- Step 5: Step-0 Online + DAgger Action-Matching Distillation of M1 ---
        perc_m: dict[str, float] = {}
        for _ in range(max(1, tr.perc_updates_per_iter)):
            b_perc = self.replay.sample_transitions(tr.perc_batch_size, include_perception=True)
            self.opts["perc"].zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_perc, perc_m = compute_perception_distill_loss(
                    self.system, b_perc, self.cfg, ema=self.ema
                )
            loss_perc.backward()
            clip_grad_double(self.system.m1_perc.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
            self.opts["perc"].step()
        self.ema.update_perc(self.system)
        metrics.update(perc_m)

        return metrics

    def _train_one_update_plan_a(
        self,
        step: int,
        amp_enabled: bool,
        metrics: dict[str, float],
    ) -> dict[str, float]:
        """Plan A / Plan A-Turbo (v10.5-safe) 7-Step Single-Loop update (Steps 2 -> 7 after Env rollout)."""
        tr = self.cfg.train
        in_stage0 = step <= tr.wm_only_iters
        is_turbo = bool(tr.plan_a_turbo and isinstance(self.system.m6_succ, ActionConditionedHadamardQSuccessor))

        # --- Step 2: Isolated M2 (Metric-Aligned Encoder) + M7 (Wrist/Root Readout) ---
        # When Phase-0 C1 Sobolev M2 is loaded & frozen, keep M2 100% stationary and train only M7 readout!
        m2_utd = 1 if self._m2_frozen else (tr.plan_a_m2_stage0_utd if in_stage0 else 1)
        m2_m: dict[str, float] = {}
        for _ in range(max(1, m2_utd)):
            pair_b = self.replay.sample_metric_pairs(tr.bfm_batch_size)
            self.opts["task"].zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_m2, m2_m = compute_plan_a_m2_loss(self.system, pair_b, self.cfg)
            loss_m2.backward()
            task_params = (
                list(self.system.m7_readout.parameters())
                if self._m2_frozen
                else (list(self.system.m2_task.parameters()) + list(self.system.m7_readout.parameters()))
            )
            clip_grad_double(
                task_params,
                self.cfg.optim.grad_clip_norm,
                self.cfg.optim.grad_clip_elem,
            )
            self.opts["task"].step()
        metrics.update(m2_m)

        # --- Step 3: M4 2x World Model Ensemble (independent shuffles + 85% Bootstrap + NO impact frames!) ---
        wm_members = (
            list(self.system.m4_wm.members)
            if isinstance(self.system.m4_wm, WorldModelEnsemble)
            else [self.system.m4_wm]
        )
        wm_mses: list[float] = []
        wm_bces: list[float] = []
        wm_skips = 0.0
        for m_idx, wm_net in enumerate(wm_members):
            opt_wm = self.opts[f"wm_{m_idx}"] if f"wm_{m_idx}" in self.opts else self.opts["wm"]
            guard = self.wm_guards[m_idx]
            for _ in range(max(1, tr.plan_a_wm_utd)):
                win = self.replay.sample_clean_windows(
                    tr.wm_batch_size,
                    k=tr.wm_window_k,
                    mirror_prob=self.cfg.data.mirror_prob,
                    hard_contact_ratio=tr.plan_a_wm_hard_contact_ratio,
                )
                opt_wm.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    loss_wm, wm_m = compute_plan_a_wm_member_loss(
                        wm_net, win, bootstrap_prob=tr.plan_a_wm_bootstrap_prob
                    )
                wm_ok = guard.check_and_update(loss_wm)
                if wm_ok.item() > 0.5:
                    loss_wm.backward()
                    clip_grad_double(wm_net.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
                    opt_wm.step()
                wm_mses.append(wm_m["wm_mse"])
                wm_bces.append(wm_m["wm_bce"])
            wm_skips += float(guard.skipped.item())
        metrics["wm_mse"] = sum(wm_mses) / float(max(1, len(wm_mses)))
        metrics["wm_bce"] = sum(wm_bces) / float(max(1, len(wm_bces)))
        metrics["wm_skipped"] = wm_skips

        # --- Step 4: M5 (Privileged) + M6 (Hadamard Alignment / Action-Q Successor) with STRICT sg[M2] ---
        psi_losses: list[float] = []
        last_psi_m: dict[str, float] = {}
        for u_idx in range(max(1, tr.plan_a_psi_utd)):
            if is_turbo:
                win_psi = self.replay.sample_clean_windows(
                    tr.bfm_batch_size,
                    k=max(1, tr.plan_a_td_n),
                    mirror_prob=0.0,
                    include_task=True,
                    env1_ratio=tr.plan_a_env1_ratio,
                )
                if u_idx == 0:
                    self.system.m3_actor.update_obs_norm(win_psi["o_t"])
                    if in_stage0:
                        self.ema.m3_actor_ema.obs_mean.copy_(self.system.m3_actor.obs_mean)
                        self.ema.m3_actor_ema.obs_std.copy_(self.system.m3_actor.obs_std)
                        self.ema.m3_actor_ema.obs_norm_count.copy_(self.system.m3_actor.obs_norm_count)
                self.opts["bfm"].zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    loss_psi, psi_m = compute_plan_a_turbo_nstep_td_loss(
                        self.system,
                        self.ema,
                        win_psi,
                        self.cfg,
                        motion_bank=self.train_bank,
                        use_ema_actor=not in_stage0,
                    )
            else:
                b_psi = self.replay.sample_stratified(
                    tr.bfm_batch_size, env1_ratio=tr.plan_a_env1_ratio, include_perception=False
                )
                if u_idx == 0:
                    self.system.m3_actor.update_obs_norm(b_psi["o_t"])
                    if in_stage0:
                        self.ema.m3_actor_ema.obs_mean.copy_(self.system.m3_actor.obs_mean)
                        self.ema.m3_actor_ema.obs_std.copy_(self.system.m3_actor.obs_std)
                        self.ema.m3_actor_ema.obs_norm_count.copy_(self.system.m3_actor.obs_norm_count)
                self.opts["bfm"].zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    loss_psi, psi_m = compute_plan_a_hadamard_td_loss(
                        self.system, self.ema, b_psi, self.cfg, motion_bank=self.train_bank
                    )
            v_ok = self.v_guard.check_and_update(loss_psi.detach())
            if v_ok.item() > 0.5:
                loss_psi.backward()
                clip_grad_double(
                    list(self.system.m5_priv.parameters()) + list(self.system.m6_succ.parameters()),
                    self.cfg.optim.grad_clip_norm,
                    self.cfg.optim.grad_clip_elem,
                )
                self.opts["bfm"].step()
                self.ema.update_bfm_target(self.system, step=step)
            psi_losses.append(psi_m["loss_s"])
            last_psi_m = psi_m
        metrics.update(last_psi_m)
        metrics["loss_s"] = sum(psi_losses) / float(max(1, len(psi_losses)))
        metrics["v_skipped"] = float(self.v_guard.skipped.item())

        # --- Step 5: M8 (CPR Discriminator WGAN-GP) + M9 (Q_CPR) + M10 (Q_AUX 6-dim Safety) ---
        # Skip wasted WGAN-GP compute in pure Stage-1 STEVE when both w_cpr == 0 and w_aux == 0!
        if tr.plan_a_w_cpr > 0.0 or tr.plan_a_w_aux > 0.0:
            b_cpr = self.replay.sample_stratified(
                min(tr.bfm_batch_size, 1024), env1_ratio=tr.plan_a_env1_ratio, include_perception=False
            )
            exp_b = self.train_bank.sample_cpr_expert_batch(b_cpr["x_wm"].shape[0])
            self.opts["disc"].zero_grad(set_to_none=True)
            self.opts["critics"].zero_grad(set_to_none=True)
            loss_disc, loss_critics, cpr_m = compute_cpr_and_aux_losses(
                self.system, self.ema, b_cpr, exp_b, self.cfg, aux_only=True
            )
            loss_disc.backward()
            clip_grad_double(self.system.m8_disc.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
            self.opts["disc"].step()

            loss_critics.backward()
            clip_grad_double(
                list(self.system.m9_q_cpr.parameters()) + list(self.system.m10_q_aux.parameters()),
                self.cfg.optim.grad_clip_norm,
                self.cfg.optim.grad_clip_elem,
            )
            self.opts["critics"].step()
            self.ema.update_critics_target(self.system)
            metrics.update(cpr_m)
        else:
            metrics.update(
                {"loss_disc": 0.0, "loss_qcpr": 0.0, "loss_qaux": 0.0, "r_cpr_mean": 0.0, "r_aux_mean": 0.0}
            )

        # --- Step 6: M3 Actor Single-Source 2x2 STEVE-BPTT (Unlocked after Stage 0) ---
        if not in_stage0:
            frozen_mods = (
                self.system.m1_perc,
                self.system.m2_task,
                self.system.m4_wm,
                self.system.m5_priv,
                self.system.m6_succ,
                self.system.m9_q_cpr,
                self.system.m10_q_aux,
            )
            for mod in frozen_mods:
                _set_requires_grad(mod, False)

            b_act = self.replay.sample_stratified(
                tr.actor_batch_size, env1_ratio=tr.plan_a_env1_ratio, include_perception=True
            )
            do_cos = (step % max(1, tr.log_every) == 0) or (step == tr.wm_only_iters + 1)
            self.opts["actor"].zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                if is_turbo:
                    loss_pi, act_m = compute_plan_a_turbo_actor_loss(
                        self.system,
                        b_act,
                        self.cfg,
                        step,
                        motion_bank=self.train_bank,
                        compute_cos_probe=do_cos,
                    )
                else:
                    loss_pi, act_m = compute_plan_a_actor_steve_loss(
                        self.system,
                        b_act,
                        self.cfg,
                        step,
                        motion_bank=self.train_bank,
                        compute_cos_probe=do_cos,
                    )
            loss_pi.backward()
            clip_grad_double(self.system.m3_actor.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
            self.opts["actor"].step()
            self.ema.update_actor(self.system)
            if "plan_a/cos_g0_gH" in act_m:
                self._last_cos_g0_gH = act_m["plan_a/cos_g0_gH"]
            else:
                act_m["plan_a/cos_g0_gH"] = self._last_cos_g0_gH
            metrics.update(act_m)

            for mod in frozen_mods:
                if mod is self.system.m2_task and self._m2_frozen:
                    continue
                _set_requires_grad(mod, True)
        else:
            metrics.update({
                "loss_pi": 0.0, "J_mb": 0.0, "J_bfm": 0.0, "q_cpr": 0.0, "q_aux": 0.0,
                "H_eff": 0.0, "a_bfm": 0.0,
                "plan_a/j_plan_a": 0.0, "plan_a/p_anchor_0": 0.0, "plan_a/p_anchor_H": 0.0,
                "plan_a/eff_horizon": 0.0,
                "plan_a/eff_horizon_env1": 0.0, "plan_a/eff_horizon_env2": 0.0,
                "plan_a/g0_gH_gap_env1": 0.0, "plan_a/var_reduction_ratio": 1.0,
                "plan_a/wm_disagreement": 0.0, "plan_a/cos_g0_gH": 0.0,
            })

        # --- Step 7: M1 Online + DAgger Distillation + EMA ---
        perc_m: dict[str, float] = {}
        for _ in range(max(1, tr.perc_updates_per_iter)):
            b_perc = self.replay.sample_transitions(tr.perc_batch_size, include_perception=True)
            self.opts["perc"].zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss_perc, perc_m = compute_perception_distill_loss(
                    self.system, b_perc, self.cfg, ema=self.ema
                )
            loss_perc.backward()
            clip_grad_double(self.system.m1_perc.parameters(), self.cfg.optim.grad_clip_norm, self.cfg.optim.grad_clip_elem)
            self.opts["perc"].step()
        self.ema.update_perc(self.system)
        metrics.update(perc_m)
        return metrics

    def save_checkpoint(self, tag: str) -> Path:
        ckpt_path = self.run_dir / f"ckpt_{tag}.pt"
        payload = {
            "step": self.step_idx,
            "total_env_steps": self.total_env_steps,
            "config": self.cfg.to_dict(),
            "system": self.system.state_dict(),
            "ema": self.ema.state_dict(),
            "opts": {k: v.state_dict() for k, v in self.opts.items()},
            "rms_mb": self.rms_mb.state_dict(),
            "rms_bfm": self.rms_bfm.state_dict(),
            "wm_guard": self.wm_guard.state_dict(),
            "v_guard": self.v_guard.state_dict(),
            "pcgrad": self.pcgrad.state_dict(),
        }
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)

        # Prune older numeric checkpoints while keeping recent keep_ckpts
        numeric = sorted(
            [p for p in self.run_dir.glob("ckpt_*.pt") if p.stem.split("_")[-1].isdigit()],
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        while len(numeric) > self.cfg.train.keep_ckpts:
            old = numeric.pop(0)
            old.unlink(missing_ok=True)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.train_device, weights_only=False)
        self.system.load_state_dict(ckpt["system"])
        self.ema.load_state_dict(ckpt["ema"])
        for k, opt in self.opts.items():
            if k in ckpt.get("opts", {}):
                opt.load_state_dict(ckpt["opts"][k])
        self.rms_mb.load_state_dict(ckpt["rms_mb"])
        self.rms_bfm.load_state_dict(ckpt["rms_bfm"])
        self.wm_guard.load_state_dict(ckpt["wm_guard"])
        self.v_guard.load_state_dict(ckpt["v_guard"])
        if "pcgrad" in ckpt:
            self.pcgrad.load_state_dict(ckpt["pcgrad"])
        self.step_idx = int(ckpt["step"])
        self.total_env_steps = int(ckpt["total_env_steps"])

    def warm_start_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Warm-start weights & EMA from a peak checkpoint while resetting step & optimizer LR schedule cleanly.

        Copies peak EMA weights into live trainable modules (M1, M3, M6, M9, M10) so fine-tuning
        begins directly at the peak EMA optimum rather than noisy raw weights.
        """
        ckpt = torch.load(path, map_location=self.train_device, weights_only=False)
        self.system.load_state_dict(ckpt["system"])
        self.ema.load_state_dict(ckpt["ema"])
        # Promote peak EMA weights into live trainable modules
        self.system.m1_perc.load_state_dict(self.ema.m1_perc_ema.state_dict())
        self.system.m3_actor.load_state_dict(self.ema.m3_actor_ema.state_dict())
        self.system.m6_succ.load_state_dict(self.ema.m6_succ_ema.state_dict())
        self.system.m9_q_cpr.load_state_dict(self.ema.m9_q_cpr_ema.state_dict())
        self.system.m10_q_aux.load_state_dict(self.ema.m10_q_aux_ema.state_dict())
        if "rms_mb" in ckpt:
            self.rms_mb.load_state_dict(ckpt["rms_mb"])
        if "rms_bfm" in ckpt:
            self.rms_bfm.load_state_dict(ckpt["rms_bfm"])
        # Keep Sobolev M2 frozen across Stage-2 warm-start when requested (zero standing/flip drift!)
        if self.cfg.train.plan_a_m2_freeze_online:
            self._m2_frozen = True
            _set_requires_grad(self.system.m2_task, False)
            self.system.m2_task.eval()
        # Keep M1 actively mixed right from Step 0 on warm-start (M1 is already converged!)
        self.cfg.train.plan_a_m1_mix_start_iter = 0
        self.cfg.train.plan_a_m1_mix_end_iter = 1
        self.cfg.save_json(self.run_dir / "config.json")
        # Reset guards cleanly for new fine-tuning stage
        self.wm_guard = ScalarGuardEMA(mult=self.cfg.optim.wm_guard_mult).to(self.train_device)
        self.wm_guards = [
            ScalarGuardEMA(mult=self.cfg.optim.wm_guard_mult).to(self.train_device) for _ in self.wm_guards
        ]
        self.v_guard = ScalarGuardEMA(mult=self.cfg.optim.v_guard_mult).to(self.train_device)
        # Fresh step & best trackers for new fine-tuning stage
        self.step_idx = 0
        self.total_env_steps = 0
        self._r_mb_ema = None
        self._best_r_mb_ema = -1.0e9
        self._last_best_save_step = -1000
        return {
            "source_step": int(ckpt.get("step", 0)),
            "source_env_steps": int(ckpt.get("total_env_steps", 0)),
        }

    def train(self) -> dict[str, Any]:
        """Run full single-loop training (with async 2-GPU overlap when mode == pipeline2gpu)."""
        tr = self.cfg.train
        t_start = time.time()

        # Initial replay warmup (2+ chunks so depth history >= 36 frames & K=12 WM windows are populated cleanly)
        min_chunks = max(2, (self.replay.max_age + tr.wm_window_k + 8) // tr.collect_horizon + 1)
        self._sync_collector_weights(use_ema_actor=self.step_idx >= tr.actor_ema_collect_after)
        for _ in range(min_chunks):
            chunk, _ = self.collect_rollout_chunk(self.step_idx)
            self.replay.push_chunk(chunk)
            self.total_env_steps += tr.collect_horizon * self.env.num_envs

        executor = ThreadPoolExecutor(max_workers=1) if self.is_pipeline else None
        pending_fut: Future[tuple[dict[str, torch.Tensor], dict[str, float]]] | None = None
        last_metrics: dict[str, float] = {}

        try:
            if self.is_pipeline and executor is not None:
                pending_fut = executor.submit(self.collect_rollout_chunk, self.step_idx)

            upc = max(1, tr.updates_per_collect)
            while self.step_idx < tr.total_iters:
                t0 = time.time()
                n_upd = min(upc, tr.total_iters - self.step_idx)
                upd_m: dict[str, float] = {}
                if self.is_pipeline and executor is not None and pending_fut is not None:
                    # Overlap `n_upd` GPU-1 gradient steps with 1 GPU-0 rollout chunk!
                    for _ in range(n_upd):
                        upd_m = self.train_one_update(self.step_idx)
                        self.step_idx += 1
                    chunk, col_m = pending_fut.result()
                    self.replay.push_chunk(chunk)
                    self.total_env_steps += tr.collect_horizon * self.env.num_envs
                    self._sync_collector_weights(use_ema_actor=self.step_idx >= tr.actor_ema_collect_after)
                    if self.step_idx < tr.total_iters:
                        pending_fut = executor.submit(self.collect_rollout_chunk, self.step_idx)
                else:
                    chunk, col_m = self.collect_rollout_chunk(self.step_idx)
                    self.replay.push_chunk(chunk)
                    self.total_env_steps += tr.collect_horizon * self.env.num_envs
                    for _ in range(n_upd):
                        upd_m = self.train_one_update(self.step_idx)
                        self.step_idx += 1

                dt_chunk = time.time() - t0
                fps = (tr.collect_horizon * self.env.num_envs) / max(1e-6, dt_chunk)

                row: dict[str, Any] = {
                    "step": self.step_idx,
                    "env_steps": self.total_env_steps,
                    "elapsed_s": round(time.time() - t_start, 2),
                    "fps": round(fps, 1),
                    "upd_per_s": round(n_upd / max(1e-6, dt_chunk), 2),
                    **col_m,
                    **upd_m,
                }
                if torch.cuda.is_available():
                    row["vram_sim_gb"] = round(torch.cuda.max_memory_allocated(self.sim_device) / 1e9, 2)
                    row["vram_train_gb"] = round(torch.cuda.max_memory_allocated(self.train_device) / 1e9, 2)
                last_metrics = row

                # Smooth moving-average env_r_mb tracker -> auto-save ckpt_best.pt so peak weights are never lost!
                r_mb_cur = float(col_m["env_r_mb"])
                if self._r_mb_ema is None:
                    self._r_mb_ema = r_mb_cur
                else:
                    self._r_mb_ema = 0.90 * self._r_mb_ema + 0.10 * r_mb_cur
                row["env_r_mb_ema"] = round(self._r_mb_ema, 4)

                min_best_step = max(tr.wm_only_iters + 120, 120)
                if (
                    self.step_idx >= min_best_step
                    and self._r_mb_ema > self._best_r_mb_ema
                    and (self.step_idx - self._last_best_save_step) >= 100
                ):
                    self._best_r_mb_ema = self._r_mb_ema
                    self._last_best_save_step = self.step_idx
                    self.save_checkpoint("best")
                    print(
                        f"  >>> [ckpt_best.pt updated @ step {self.step_idx}] env_r_mb_ema={self._best_r_mb_ema:.4f}",
                        flush=True,
                    )

                prev_bucket = (self.step_idx - n_upd) // max(1, tr.log_every)
                cur_bucket = self.step_idx // max(1, tr.log_every)
                if cur_bucket > prev_bucket or self.step_idx <= n_upd or self.step_idx == tr.total_iters:
                    with open(self._metrics_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    if tr.use_plan_a:
                        print(
                            f"[grad {self.step_idx:6d}/{tr.total_iters}] "
                            f"env_steps={self.total_env_steps/1e6:6.2f}M fps={fps:7.0f} upd/s={row['upd_per_s']:.1f} "
                            f"r_mb={row['env_r_mb']:.3f}({self._r_mb_ema:.3f}) r_aux={row['env_r_aux']:.3f} "
                            f"wm={row['wm_mse']:.3f} iso={row.get('plan_a/eps_iso_mae', 0.0):.4f} "
                            f"psi={row['loss_s']:.4f} vq={row.get('plan_a/v_psi_mean', 0.0):.3f}±{row.get('plan_a/v_psi_std', 0.0):.3f} "
                            f"J*={row.get('plan_a/j_plan_a', 0.0):.3f} "
                            f"eh=({row.get('plan_a/eff_horizon_env1', 0.0):.1f}/{row.get('plan_a/eff_horizon_env2', 0.0):.1f}) "
                            f"p0/H=({row.get('plan_a/p_anchor_0', 0.0):.2f}/{row.get('plan_a/p_anchor_H', 0.0):.2f}) "
                            f"gap={row.get('plan_a/g0_gH_gap_env1', 0.0):.3f} cos={row.get('plan_a/cos_g0_gH', 0.0):+.2f} "
                            f"perc={row['perc_env']:.3f} dag={row.get('perc_dagger', 0.0):.4f} "
                            f"rec=({row.get('rec_bin/b0', 0.0):.2f}/{row.get('rec_bin/b1', 0.0):.2f}/{row.get('rec_bin/b2', 0.0):.2f}/{row.get('rec_bin/b3', 0.0):.2f}) "
                            f"lr={row.get('lr_muon', 0.0):.1e} vram=({row.get('vram_sim_gb', 0):.1f}/{row.get('vram_train_gb', 0):.1f}GB)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[grad {self.step_idx:6d}/{tr.total_iters}] "
                            f"env_steps={self.total_env_steps/1e6:6.2f}M fps={fps:7.0f} upd/s={row['upd_per_s']:.1f} "
                            f"r_mb={row['env_r_mb']:.3f}({self._r_mb_ema:.3f}) r_aux={row['env_r_aux']:.3f} "
                            f"wm={row['wm_mse']:.3f} s_td={row['loss_s']:.4f} "
                            f"perc={row['perc_env']:.3f} dag={row.get('perc_dagger', 0.0):.4f} "
                            f"cos={row.get('diag/cos_g0_g1', 0.0):+.2f} rat={row.get('diag/raw_norm_ratio', 1.0):.2f} "
                            f"dphi={row.get('diag/delta_phi_std_env1', 0.0):.4f} lr={row.get('lr_muon', 0.0):.1e} "
                            f"vram=({row.get('vram_sim_gb', 0):.1f}/{row.get('vram_train_gb', 0):.1f}GB)",
                            flush=True,
                        )

                prev_ck = (self.step_idx - n_upd) // max(1, tr.ckpt_every)
                cur_ck = self.step_idx // max(1, tr.ckpt_every)
                if cur_ck > prev_ck or self.step_idx == tr.total_iters:
                    self.save_checkpoint(f"{self.step_idx:06d}")
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        self.save_checkpoint("final")
        return last_metrics
