# BeMimic `v10 (Plan A v1)` 崩溃复盘与 `Plan A v2` 修复方案

> 完整图文报告与审批件见 `/root/.gemini/antigravity/brain/ae14561a-4544-4f0e-9aea-3277eb72be7b/v10_planA_collapse_diagnosis_and_v2_fix.md`。

- **运行目录**：`runs/bemimic_base_2gpu_8196_v10_planA`（停于 Step `3144`；已评估 `ckpt_best @ 2454` 与 `ckpt_003000`）
- **320-env 闭环表现（EMA, M1_deploy, val）**：
  - `ckpt_best @ 2454`：`loco_dance = 0.183`（`22.9%`），`flip = 0.176`，`climb = 0.157`，`carry = 0.143`（grasp `6.4%`），ONNX FP16 `4.43 ms`。
  - `ckpt_003000`：`loco_dance = 0.171`，视频呈现盘腿静坐坍缩（`pelvis_z = 0.15m`, `tilt = 8.8°`, `r_MB = 0.001`）。
- **五大实锤根因**：
  1. `M6` Hadamard 后继在 `gamma = 0.98` + 1 步 TD (`2%` 信号) + EMA `0.995` 下停滞在 `V_Psi = 0.54 ± 0.006`（而 `r* = 0.84`），导致 STEVE 目标 `91.5%` 权重失能；
  2. `M10 Q_AUX` 反向梯度（`cos = -0.978`）在衰减后的 STEVE 主梯度下反客为主，驱动策略盘腿静坐规避 `c_slip / c_limit`；
  3. 固定 `var_eps = 1e-4` 远大于真实集成方差（`1e-6 ~ 3e-5`），令 STEVE 退化为全视野 `1/10` 均匀平均（`eff_h = 4.4 / 4.4`）；
  4. Step `2500` 在站立尚未收敛时硬切换关闭 `phase1_fall_reset` 并开启 `2000 N` 击倒，瞬间用 80% 躺地帧淹没 Buffer 触发断崖崩溃；
  5. `M2` 虽在站立 `policy_vs_ref` 达到 `MAE = 0.0177, corr = 0.992`，但 `w_uniform = 0.05` 干扰全局对齐且 `K_phys` 缺少陡峭防坐地高度门控。
- **`Plan A v2 (v10.1)` 五项修复**：`n=8` 步 Hadamard `TD(λ)` + `γ=0.95` + 快 EMA；Stage 1 `w_aux = w_cpr = 0`；自适应 `var_eps = 1e-7 + 0.05 * median(var_h)`；`w_uniform = 0.005, w_metric = 5.0` + `K_phys` 对称高度门控；指标门控分阶段（Stage 1 保持跌倒重置至站立达标后再开 2000 N 击倒）。
