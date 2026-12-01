# BeMimic `v4` 深度根因诊断报告与 `v5` 优化方案

> 持久化副本，对应实验目录 `/data/kk/BeMimic/runs/bemimic_base_2gpu_4096_v4` 与诊断数据 `/data/kk/BeMimic/runs/bemimic_base_2gpu_4096_v4/evaluation/deep_diagnostic_v4.json`。

## 1. 核心诊断结论

通过对 `bemimic_base_2gpu_4096_v4`（3,000 步 / `33.03M` env steps）执行坐标系一致性校验、世界模型 1~8 步开环误差评测、真实物理有限差分梯度对齐验真（Gradient Oracle）及 MuJoCo EGL 6 场景闭环录像，确认了 5 项精确根因：

1. **P0 — `M9 (Q_CPR)` 反向梯度劫持 Actor**：`M8` 判别器过早饱和（`loss_disc=0.06`），导致 `Q_cpr` 对动作的梯度模长高达 `0.0111`（`J_mb` 的 **33×**、`J_bfm` 的 **2,560×**），且在真实 MuJoCo-Warp 仿真中与真实回报**完全反向**（`Δr(+g) = -0.00320` vs `Δr(-g) = +0.00255`）。相反，`M4`（`J_mb_8step`）与 `M6`（`J_bfm_step0`）**100% 与真实物理正向对齐**（`M4` 1~8 步 `r_MB` 相关系数高达 `0.946 ~ 0.997`）。
2. **P0 — 想象视野过短（`H=8` = 0.16 s）且缺末端 `V(s_H)` 引导**：`v4_final` 在平地 `t=1.0s` 已学出 **`99.2%` 直立率**（纯参考角开环为 `0.0%`），但因 `0.16 s` 短于单步步态周期且 `J_bfm` 梯度偏弱 78×，策略无法预见 0.5~1.0 s 后的重心后漂，导致 `t=1.0~2.0s` 必然倾倒。
3. **P1 — `M3 Actor` 缺少输入归一化**：`o_hist (990D)` 未经 `RunningMeanStd` 归一化，高幅值速度项淹没姿态倾角信号。
4. **P1 — `M4` 缺少 `wm_only` 预热、`rot6d` 正交化与精确参考帧序列**：此前想象每步采用两帧线性插值而非从 `MotionBank` 精确索引 `ref(f_0 + k)`，且 `M4` 拟合批次量仅为 `BlinkMorphMimic` 的 1/10。
5. **P2 — 物理参数与步数预算**：需对齐 `mjlab` 官方 Unitree G1 29-DoF 的 `kp / kd / effort_limit / armature`，并采用 Stage-1（6,000 步立稳与全技能精跟踪）→ Stage-2（续训 6,000 步 2000 N 击倒与躺卧起身）的分阶段验收门禁。

## 2. `v5` 优化方案摘要

1. 根除 `Q_cpr` 反向梯度干扰（Stage-1 置 `w_cpr = 0`），并将 `M10` 升级为想象轨迹上的 GAE($\lambda=0.95$) 价值引导 `V(ŝ_H)`；
2. 在 `M3 Actor` 内置 `RunningMeanStd` 输入归一化（随权重/ONNX 一体导出）；
3. 加入 `wm_only_iters = 300` 世界模型预热、`M4` 可微 `rot6d` Gram-Schmidt 正交化、Replay 精确 `(clip_id, clip_frame)` 索引 `ref(f_0 + k)`、扩大 `M4` 拟合批次（`6 × 1024`）并将想象视野平滑增至 `H = 16` + 末端 `V(ŝ_H)`；
4. 均衡 `M6 (Step-0 BFM)` 与 `J_mb` 的梯度尺度；
5. 对齐 `mjlab` 官方 Unitree G1 PD 参数与力矩限幅；
6. 实行 Stage-1（直立率 >80%、`r_MB > 0.65`）→ Stage-2（2000 N `SR-R > 70%`）双门禁验收，每次评估自动输出指标表格与 6 场景 MP4 视频画廊。
