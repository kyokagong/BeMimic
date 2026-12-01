# BeMimic `v9 (Plan C)` 5,000 步复盘诊断与 `v10 (Plan B)` 优化方案

> 完整图文复盘报告与交互审批件见 `/root/.gemini/antigravity/brain/ae14561a-4544-4f0e-9aea-3277eb72be7b/v9_planC_review_and_v10_planB.md`。

- **运行目录**：`runs/bemimic_base_2gpu_8196_v9_planC`（5,000 steps / 109.89M env steps / 8196 envs / EMA / val）
- **核心评估**：`loco_dance r_MB = 0.255`（直立 `29.6%`, `MPJPE = 322.8 mm`）、`flip = 0.246`、`climb = 0.204`、`carry = 0.165`（抓取 `15.0%`）、`2000N SR-R = 0.0%`、ONNX FP16 `4.51 ms`。
- **Plan C 6 探针结论**：`pcgrad_triggered = 9.7%`（绿），`cos_g0_g1` 后期 `+0.060` / `raw_norm_ratio = 5.66x` / `delta_phi_std_env2 = 0.0045`（黄），`env1_mpjpe = 322.8mm` / `env2_fall_sr = 0.0%`（双红）→ 按 `docs/design/planC.html` 第 6 节决策树，**切换路径 2（Plan B：纯物理单尺度 TD-MPC2 / λ-MVE）**。
- **五大根因**：
  1. `M5_priv` 梯度审计证实 `J_bfm (Delta-Phi)` 仍与 `J_mb` 强反向（`cos = -0.842`）；
  2. 去掉末端 $V(s_H)$ 后仅剩 0.32s 视野导致 `t ≈ 1.46s` 统一倾倒，而未受 OOD 利用的 `M10` 恰恰呈现 `+0.718 ~ +0.918` 强正对齐；
  3. `EMAGradNormPCGrad` 将躺地 `Env 2` 弱梯度放大 `3.3x` 占去 50% Muon 步数，且躺地奖励被 `h_gate = exp(-12*0.61^2) = 0.0115` 锁死在零梯度区；
  4. 5,000 步从零训练过早将 `muon_lr` 余弦降至 `2e-5`，同时 `0.01 * smooth_pen` 触发反向红旗（`cos = -0.231`）、`r_rz` 高度梯度仅 `1.2%~3.9%`；
  5. Step-0 直接 `75%` 混入未收敛 `M1` 噪声拖慢底座站立收敛。
- **`v10`（Plan B）两阶段方案**：
  - **Stage 1 (`v10a`, 5,000 steps, 8196 envs)**：升级 `M10` 为**无动作在策略想象 GAE 状态价值 $V_\psi(\hat{s}_H)$** + `||g(V_H)|| <= 1.0 * ||g(J_mb)||` 梯度护栏 + 移除 Actor BFM 项 + 强化 `r_rz`（`0.18 -> 0.28`）+ `w_smooth = 0.003` + `wm_window_k = 8` + `muon_lr = 2e-4` 恒定至 Step 3500 + `actor_m1_mix_prob: 0 -> 0.75`（Step 1000→2500）+ 100% 站立多技能训练。
  - **Stage 2 (`v10b`, 3,000 steps 续训)**：开启 `tau_cmd = 1.0` 躺地初始化（25%）+ `2000 N` 击倒 + **无门控密集起身奖励** + `0.80 / 0.20` 限幅 PCGrad（Env 2 放大上限 `1.5x`）。
