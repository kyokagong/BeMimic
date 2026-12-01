---
name: rl-reward-analysis
description: >-
  Diagnoses reinforcement learning reward composition, effective Actor gradient
  contributions (post-RMS normalization), critic saturation, WM-vs-env reward
  bias, and reward hacking for BeMimic checkpoints. Use after every training
  evaluation, or whenever convergence is slower than expected, skills regress,
  or policies exhibit reward hacking (e.g. crouching/sitting, jitter, early falls).
---

# BeMimic RL Reward & Gradient Contribution Analysis

Use this skill after closed-loop evaluation to determine **why** a policy converged, stalled, or exploited a reward loophole—by measuring both **scalar sub-reward shares** and **true Actor parameter L2 gradient norms / cosine alignments**.

## Quick Run Command

Run the bundled analyzer script [analyze_reward_and_grads.py](./scripts/analyze_reward_and_grads.py) inside the read-only training container (mounting the Warp kernel cache so execution finishes in ~15–25 s):

```bash
docker run --rm --gpus '"device=3"' --ipc=host \
  -v /data/kk/BeMimic:/data/kk/BeMimic \
  -v /data/kk/data:/data/kk/data:ro \
  -v /data/kk/wammimic:/data/kk/wammimic:ro \
  -v /data/kk/BeMimic/runs/.warp_cache:/home/isaaclab/.cache/warp \
  -w /data/kk/BeMimic -e PYTHONPATH=/data/kk/BeMimic \
  blinkmorphmimic:train-warp-workspace-20261121 \
  python .agents/skills/rl-reward-analysis/scripts/analyze_reward_and_grads.py \
    --run-dir /data/kk/BeMimic/runs/<run_name> \
    --checkpoint ckpt_best.pt \
    --skills loco_dance,flip,climb,carry \
    --out /data/kk/BeMimic/runs/<run_name>/evaluation/reward_analysis_best.json
```

Useful flags:
- `--use-m5` — inspect privileged teacher (`M5`) instead of deploy hotpath (`M1`, default).
- `--raw-weights` — inspect RAW weights instead of TRUE EMA (default loads `ThreeWayEMA`).
- `--rollout-steps 150` — closed-loop steps per skill for reward decomposition (default 150 = 3.0 s).
- `--grad-skill loco_dance` — skill slice used for full BPTT Actor gradient decomposition (default `loco_dance`).

## Analysis Workflow

1. **Run the script** on the target checkpoint (typically `ckpt_best.pt` and/or `ckpt_final.pt`) using `val` split and TRUE EMA weights.
2. **Inspect the 4 output tables** (also saved to `--out` JSON):
   - **Table 1 — Env vs WM Tracking Sub-Rewards (`r_MB`)**: scalar value, share of total `r_track`, `pelvis_z` vs `ref_z` drop, `tilt_deg`, and `wm_minus_env_bias`.
   - **Table 2 — Effective Actor Gradient Budget**: raw & post-`rms_*` effective L2 gradient norm onto `M3` parameters, ratio vs `J_mb`, and `cos(g_term, g_mb)` for `J_mb`, `V_H (M10)`, `J_bfm`, `smooth_pen`, `upright_res_pen`, `q_aux_k0`, and `q_cpr_k0`.
   - **Table 3 — `differentiable_mb_reward` Sub-Term Gradients**: gradient norm and `cos` with total `J_mb` for `q`, `qd`, `bp`, `rot`, `rz`, `cos`, `h` (plus `ee` if present).
   - **Table 4 — 6-Dim Safety Penalty (`r_aux`)**: `c_rate`, `c_limit`, `c_impact`, `c_slip`, `c_ankle`, `c_stumble`.
3. **Evaluate the 6 Mandatory Red-Flag Checks** below and report every triggered flag with exact numbers.
4. **Propose Targeted Fixes** mapped directly to the triggered flags (never guess hyperparameters without checking gradient balance first).

## Mandatory Red-Flag Checklist

| Red Flag | Quantitative Trigger | Root Cause & Standard Fix |
| :--- | :--- | :--- |
| **1. Dead / Saturated Critic (`V_H`)** | `V_H` `gnorm_eff < 1e-4` OR `pct_at_clip_hi > 20%` / `pct_at_clip_lo > 20%` | Critic output hits `clip_range` ceiling (e.g., `M10` `clip_range=(-50, 5.0)` saturating when true discounted return is `~40`). Widen `clip_range` (e.g., `(-50, 80)`) and verify `V_H` gradient recovers. |
| **2. Anti-Aligned Gradient Cancellation** | Any non-primary term has `cos(g, g_mb) < -0.15` AND `gnorm_eff / gnorm_mb > 0.25`, or total opposing projection cancels `> 25%` of `J_mb` | Regularizers (`upright_res_pen`, `smooth_pen`) or auxiliary objectives (`J_bfm`, `q_cpr`, `q_aux_k0`) fight dynamics tracking. Zero/reduce weight (`upright_res_pen -> 0`, Stage-1 `alpha_bfm -> 0`). |
| **3. Normalization Noise Amplification** | `rms_bfm.std < 0.5 * min_std` or `rms_mb.std < 0.5 * min_std` | Tiny converged variance gets multiplied by `1 / min_std` (e.g., `std=0.011` clamped at `0.05` amplifies noise 7×). Raise `min_std` (e.g., `1.0` for `rms_bfm`) or disable normalization on near-constant terms. |
| **4. Squat / Sit Reward Hacking** | `ref_z - pelvis_z > 0.15 m` while `tilt_deg < 25°` AND (`r_bonus_cos + r_bonus_h`) `> 20%` of `r_track` OR `r_rz` grad share `< 8%` | Free upright bonus pays high return even while crouching/sitting. Gate bonuses with steep height decay `exp(-12 * relu(ref_z - z)^2)` and enable state-conditioned `soft_termination` in WM. |
| **5. Env vs WM Reward / Termination Mismatch** | `abs(r_mb_wm - r_track) > 0.05` OR env resets on falls while WM `c_hat` stays `~1.0` | Missing sub-terms in `differentiable_mb_reward` (e.g., `r_ee`) or `done_logit` trained only on `extreme_done`. Align WM reward formula with env and add analytic `soft_termination` (off for `is_fallen_t0` in Stage-2). |
| **6. Sub-Term Internal Conflict** | `cos(g_sub, g_mb) < -0.20` for a pose/vel sub-term (e.g., `qd` fighting `q`/`bp`) | Velocity kernel scale or weight conflicts with posture recovery. Rebalance kernel width/weight or verify reference velocity alignment. |

## Validation

Confirm before finalizing any reward analysis report:
- Output JSON exists and contains zero `NaN`/`Inf` entries.
- Checkpoint path, iteration, `weight_type` (`EMA` vs `RAW`), perception mode (`M1` vs `M5`), and `split="val"` are explicitly stated.
- Effective gradient norms reflect the **actual** `rms_mb`/`rms_bfm` stats stored inside the checkpoint (not raw unnormalized tensors).
