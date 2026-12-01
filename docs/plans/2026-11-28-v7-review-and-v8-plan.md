# BeMimic `v7` Stage-1 评估、`rl-reward-analysis` 深度诊断与 `v8` 优化方案

> 运行目录：`/data/kk/BeMimic/runs/bemimic_base_2gpu_8196_v7`（`8196 envs`，`5,000` 步 / `109.9M` env steps，耗时 `154.8 min`，显存 `7.3 / 10.8 GB`，FP16 ONNX `4.33 ms`）。

## 一、核心审计结论（`rl-reward-analysis` + 16 步梯度 Oracle）

### 已 100% 验真有效的 `v7` 改进（全部保留）
1. **WM 与环境奖励 1:1 对齐**：`wm_minus_env_bias = +0.0106`（Red Flag #5 清零）。
2. **蹲坐刷分彻底根除**：倒地/坐地时 `r_MB = 0.001`（vs `v6` `+0.20`）。
3. **`M10` Critic 截断解除**：`clip_range=(-50, 80)` 上限饱和率 `0.0%`（Red Flag #1 清零）。
4. **`carry` 高位初始箱支撑台生效**：`obj_z` 稳在 `0.233 → 0.210 m`，`obj_vel` 降半至 `0.43 m/s`。
5. **显存与吞吐优化**：Stage-1 `alpha_bfm=0` 令 Learner 显存降至 `10.8 GB`。

### 唯一根因：离策略 `dQ/da_H` 触发 OOD Q-Exploitation
- `v7 @ step 828`（早峰）：`v_H = 4.04`，`||g(V_H)|| / ||g(J_mb)|| = 0.92`，`cos = +0.580`，收敛提速 ~3×。
- `v7 @ step 5000`：`v_H` 虚高至 `13.50`，`||g(V_H)||` 暴涨至 `J_mb` 的 **`3.66×` (`M1`) / `4.62×` (`M5`)** 且在 `M5` 处转为反向（`cos = -0.061`，抵消 `28.2%` `J_mb`），迫使策略狂甩腿（`|Δa| = 2.47`、`c_slip` 恶化 7×、`wm_mse` 炸至 `0.66`），导致 320-env 留出集 `loco_dance` 回落至 `0.272`。
- **对照铁证**：`deep_diagnostic_v7.json` 中固定 `a_H`（仅 `dQ/dx_H`）时，`V_H_at_16` 反而为 **`aligned = True`**（`Δr(+g) = +0.00112`，强于 `J_mb` 的 `+0.00070`），证明问题 100% 出在离策略 `dQ/da_H` 对抗利用。
- 次要红旗：`r_rz` 梯度占比仅 `2.3% ~ 3.3%`（Red Flag #4b），`r_h` 冲突（`cos = -0.366`，Red Flag #6）。

## 二、`v8` 根治方案（3 处精准修复，不做消融）

1. **无动作 On-Policy 想象 GAE 状态价值 $V(\hat{s}_H)$ + 梯度比例护栏**：
   - `M10` 训练与末端引导统一向动作槽传 `zeros_like(a_H)`（纯状态价值 $V(\hat{s}_H)$，彻底切断 `dQ/da_H`），Actor 端使用 `ema.m10_q_aux_ema`；
   - 在每次 `H=16` 想象滚出后计算 On-Policy GAE($\lambda=0.95$) 目标 $R_k^\lambda$ 训练 `M10`（50% 想象 GAE + 50% 真机回放 TD 锚定），仿照 BlinkMorphMimic 彻底消除离策略分布偏移；
   - 终端价值权重 `v_bootstrap_weight = 0.35` 且通过自动缩放约束 `||g(V_H)|| <= 0.8 * ||g(J_mb)||`。
2. **消除 Red Flag #4b & #6**：移除冲突项 `0.08 * h_ratio`，权重并入对称高度追踪 `r_rz`（`0.10 → 0.18`，`exp(-10 * rz_err)`），`w_smooth` 回调至 `0.010`。
3. **训练与验收**：`v8` Stage-1（`8196 envs`，`5,000` 步，从零洁净开训 ~150 min）→ 320-env EMA 评估 + 6 技能视频 + **`rl-reward-analysis` 6 项红旗 0 触发验收** → 达标后再转入 Stage-2（2000 N 击倒 + 25% 躺卧自愈）。
