# BeMimic `v8` 方案：梯度驱动的 `alpha_mb <-> alpha_bfm` 此消彼长调度 + `M10` 价值根治

> 纯设计方案（待用户审阅确认后再改码开训）。整合用户提出的「5,000 步内随梯度演化 `alpha_mb: 1.0 -> 0.5`、`alpha_bfm: 0.0 -> 0.5` 此消彼长机制」与 `v7` `rl-reward-analysis` 定位的 `M10` Q-Exploitation 根治修复。

## 一、梯度自适应此消彼长控制器（`GradAdaptiveFusionScheduler`）

1. **轻量双分支梯度探针（每 10 步测一次，额外耗时 `< 2%`）**：对 `M3` 干路末端参数分别求 $g_{\text{mb}} = \nabla(-J_{\text{mb}})$ 与 $g_{\text{bfm}} = \nabla(-J_{\text{bfm}}^{\text{raw}})$，用 EMA（`0.95`）跟踪 $N_{\text{mb}}$、$N_{\text{mb,peak}}$、$N_{\text{bfm}}$ 与方向余弦 $c_g = \cos(g_{\text{bfm}}, g_{\text{mb}})$。
2. **5,000 步此消彼长比例 $\rho(t) \in [0, 0.5]$**：
   - 包络上限：$\rho_{\text{ceil}}(t_{\text{eff}}) = 0.5 \cdot \frac{1 - \cos(\pi \cdot \text{clip}(t_{\text{eff}}/5000, 0, 1))}{2}$
   - 对齐门控：$q_{\text{align}} = \text{clip}((c_g + 0.05) / 0.30, 0, 1)$（同向放行、正交温和放行、反向自动刹车）
   - MB 成熟交棒：$q_{\text{mb\_mature}} = \text{clip}(0.5 + 0.5 (1 - N_{\text{mb}} / N_{\text{mb,peak}}), 0.5, 1.0)$
   - 平滑更新与守恒：$\rho(t) = 0.98 \rho(t-1) + 0.02 \rho_{\text{ceil}} q_{\text{align}} q_{\text{mb\_mature}} \mathbb{I}[\text{healthy}]$，$\alpha_{\text{BFM}} = \rho(t)$，$\alpha_{\text{MB}} = 1 - \rho(t)$。
3. **真实梯度空间等比对齐**：$s_{\text{match}} = \text{clip}(N_{\text{mb}} / (N_{\text{bfm}} + 10^{-6}), 0.1, 15.0)$（detached），保证融合损失 $-[\alpha_{\text{MB}} J_{\text{mb}} + \alpha_{\text{BFM}} s_{\text{match}}^{\text{sg}} J_{\text{bfm}}^{\text{raw}}]$ 在 Actor 梯度空间中严格呈现 `1.0:0.0 -> 0.5:0.5`；可选叠加强安全阀 PCGrad（当 $c_g < 0$ 时剔除对抗分量）。
4. **修复 `M6 (BFM)` 信号坍缩**：`compute_repr_and_bfm_loss` 接入 `not_done = 1 - fall_done` 与更敏锐的专属折扣 $\gamma_{\text{bfm}} = 0.95$，防止 `M6` 坍缩到 `loss_s = 0.0001`。

## 二、配套 `v8` 基础修复（承接 `v7` 审计）

1. **根治 `M10` Q-Exploitation**：动作槽恒传 `0`（纯状态价值 $V(\hat{s}_H)$，彻底切断 `dQ/da_H`）、Actor 走 `ema.m10_q_aux_ema`、接入 On-Policy 想象 GAE($\lambda=0.95$) 监督（50% 想象 GAE + 50% 真机回放 TD），加 `v_bootstrap_weight = 0.35` 与 `||g(V_H)|| <= 0.8 * ||g(J_mb)||` 梯度护栏。
2. **清除红旗 #4b & #6**：移除冲突项 `0.08 * h_ratio` 并入对称高度追踪 `r_rz`（`0.10 -> 0.18`，`exp(-10 * rz_err)`）；`w_smooth = 0.010`。
3. **训练与验收**：`8196 envs`，`5,500` 步（`300` 预热 + `5,000` 步此消彼长过渡 + `200` 步稳态抛光），TensorBoard 实时展示 `alpha_mb / alpha_bfm / grad_cos_mb_bfm / bfm_s_match`，训完跑 320-env EMA 评估 + `rl-reward-analysis` 6 项红旗审计 + 6 技能视频，达标再进 Stage-2。
