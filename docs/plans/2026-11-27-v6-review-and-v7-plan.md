# BeMimic `v6`（8196 envs，DAgger + Cosine LR）评估回顾与 `v7` 优化方案

> 同步自任务评审报告。运行目录：`/data/kk/BeMimic/runs/bemimic_base_2gpu_8196_v6`（`8196 envs`，`4,000` 步 / `88.0M` env steps，耗时 `136.2 min`，零 OOM，FP16 ONNX `4.37 ms`）。

## 一、核心突破与实测对照（留出 `val` 集，真实 EMA）

### 1. `M5 → M1` 33% 感知落差清零（128 环境，4.0 s 闭环）
- `perc_dagger` 降至 **`0.0141`**，`perc_env` 降至 **`0.464`**（突破 `v5` `0.72` 下限）。
- `v6 @ ckpt_final`：`loco_dance` 平地 `M5=0.519 / M1=0.521`（落差 `+0.4%`，`strict_4s=47.7%` vs `v5` `0%`）；`flip M1=0.740` (+24%, `strict_4s=28.9%`)；`climb M1=0.524` (直立 `72.1%`, `strict_4s=27.3%`, 2.2×)；`carry M1=0.350` (直立 `46.1%`, `strict_4s=7.8%`, 10×)。
- `v6 @ ckpt_best`（Iter `2796`）：`loco_dance` 纯 `M1` 达 **`0.797` (平地) / `0.731` (3D)**，`climb` 示范视频达 `0.631 / 77.2%` 且多尺寸反推台阶零穿模。
- 320 环境 5.0 s 严格口径：`recovery = 0.575`（MPJPE `0.213m`）、`carry = 0.297`（`grasp = 22.3%`）创全历史新高。
- `M4 (K=12)` 精度跃升：`k=1 bp_mae = 3.0mm` (-46%)，`k=8 bp_mae = 1.12cm` (-50%)，`k=16 bp_mae = 1.79cm` (-40%)。

## 二、定位出的 3 处决定性根因

1. **`J_bfm_step0` 反向噪声放大 20× + `M5` 漂移**：`loss_s = 0.0001` 时 `J_bfm_step0` 梯度萎缩至 `4.4e-6` 并转为 `aligned=False`，却被 `rms_bfm.normalize(min_std=0.05)` 放大 20× 以 `alpha_bfm=0.35` 注入；同时 `M5` 持续受 `opt_bfm` 更新，导致 `0.955` 教师自身漂移至 `0.535`。
2. **“上身直立下蹲/坐地”奖励漏洞**：`v6 @ ckpt_final` `loco_dance` 在 `t=1.6s → 3.2s` 从 `0.77m` 下蹲坐地至 `0.19m` 却保持 `tilt=4°~18°`，利用 `0.15 + 0.12*upright_cos` 与固定 `0.35m` 重置线刷 `V(s_H)`。
3. **`carry` 高位初始箱体悬空下坠**：部分 `OmniRetarget` 片段 `t=0` 时箱子位于 `obj_z=0.253m` 且无支撑台，`t=1..10` 自由落体砸向 G1（`obj_vel=0.98m/s`, `r_aux=-2.28`）。

## 三、`v7` 优化方案（不做消融，先 Stage-1C 后 Stage-2）

### Stage-1C（从 `v5/ckpt_005004.pt` 热启动，`8196 envs`，`3,000` 步，约 100 min）
1. **锁死教师零漂移 DAgger 克隆**：前 `300` 步冻结 `M3` 与 `M5`（整个 Stage-1C 保持 `M5` 冻结或 `1e-5` 极低 LR），先跑 `1,200` 步 `M1` DAgger (`4×1024`) + `M4 (K=12)`，让 `M1` 1:1 继承 `0.955 / 87%` 无下蹲教师。
2. **堵死下蹲坐地漏洞**：在 `rewards.py` 与 `world_model.py` 引入高度跌幅门控 `h_gate = exp(-12 * relu(ref_z - pelvis_z)^2)`，去掉低高度时的免费 `upright_cos` 奖励；并将 `g1_warp_env.py` Phase-1 高度重置线改为相对比例 `pelvis_z < 0.60 * ref_root_z`（`carry` 保持 `0.28m`）。
3. **消除 `J_bfm_step0` 噪声放大**：`rms_bfm` `min_std` 升至 `1.0`，Stage-1C `alpha_bfm = 0.05`，由 100% 梯度对齐的 `J_mb_16step + V_H_at_16` 主导跟踪。
4. **修复 `carry` 悬空箱支撑**：对 `has_obj & (~has_inf_boxes) & (ref_obj_z > ground_z + 0.17)` 且未抓握的初始箱体，自动用 mocap slot 0 在其正下方垫上零穿模静态支撑台。
5. **验收目标**：纯部署 `M1`（320 环境 5.0 s）达 `loco_dance > 0.80` / 直立 `> 75%`、`flip > 0.68`、`climb > 0.55`、`carry > 0.38`、`recovery > 0.65`。

### Stage-2（Stage-1C 达标并评审确认后启动，`4,000` 步）
- 关闭 Phase-1 普通跌倒重置，平滑开启 `0 → 25%` 躺卧初始化 + `2000 N × 0.06 s` 随机击倒，目标 `2000N SR-R > 70%`、躺卧连续站稳 3 s，且不掉 Stage-1 精度。
