# BeMimic 项目指南（AGENTS.md）

本指南适用于 `/data/kk/BeMimic` 仓库。项目目标是基于 [架构设计白皮书](docs/design/index.html) 构建 **BeMimic（Step-0 全程融合感知型行为世界模型）**，当前阶段**仅在仿真环境中针对 Unitree G1（29 DoF）本体**完成完整设计与实验，使单一策略具备**攀爬、跳舞、搬运、倒空翻及倒地自愈续干活**五类综合能力。

## 1. 目录结构

| 路径 | 用途 |
| --- | --- |
| `docs/design/index.html` | 核心架构白皮书（M1–M10 拓扑、张量接口、数学定理、Muon/EMA 与单循环训练配方）。 |
| `docs/plans/` | 阶段性执行方案与里程碑规划（当前主方案见 [2026-11-27-bemimic-g1-execution-plan.md](docs/plans/2026-11-27-bemimic-g1-execution-plan.md)）。 |
| `bemimic/` | Python 核心代码包，按 `config/`、`data/`、`envs/`、`models/`、`algo/`、`eval/`、`utils/` 分层。 |
| `scripts/` | 数据补齐、双卡显存压测、训练启动、多技能评估、ONNX 导出及容器封装脚本。 |
| `tests/` | 模块维度/参数量、LOGO 黎曼几何、护栏与 MuJoCo-Warp 环境的自动化回归测试。 |
| `runs/` | 派生数据集、训练日志、检查点与评估产物（禁止纳入 git 版本管理）。 |

## 2. 核心架构与算法契约

- **本体与控制频率**：仅仿真 **Unitree G1（29 DoF，14 追踪连杆，根节点 `pelvis`）**，统一 **50 Hz** 控制频率（推理预算 `< 20 ms`）。
- **10 大模块（BeMimic-Base 主线）**：
  - 部署热路径（`~7.99 M`）：`M1` 环境感知与 LOGO 锚点编码器（实时 `8×18×32` 深度 + `103D` LiDAR + 速度头 + `ObsZ` 头）、`M2` 地形无关球面任务编码器（`187D → 256D`，`‖z‖ = 16` + 0 参数 `LOGO` 对数映射）、`M3` 双分支 Actor（含姿态门控 `ref_skip`）。
  - 仅训练期（`~17.68 M`）：`M4` 半隐式结构化世界模型（`380D → 182D + 1D`，梯形漂移 `w = 0.625`，严禁含世界 `x^W, y^W, ψ^W`）、`M5` 特权地形与物理编码器（`143D → 128D`）、`M6` 2× 悲观集成 Step-0 BFM 后继引擎、`M7` 腕/根读出头、`M8` CPR 判别器（含倒地起身先验）、`M9` `Q_CPR`（2×）与 `M10` `Q_AUX`（2×，6 维安全惩罚含 `c_impact` 与 `c_stumble`）。
- **关键工程约束**：
  - **Step-0 实时深度联合训练**：从第 0 步起在 MuJoCo-Warp 中开启 `8×18×32` 深度射线渲染，与主循环同步蒸馏 `M1`。
  - **倒地不停训 + 冲击断点**：关闭普通倒地硬终止，支持 25% 地面躺卧初始化与随机 `2000 N × 0.3 s` 击倒扰动；冲击/重置帧必须标注 `impact_break`，禁止进入 `M4` 的 `k = 8` 拟合窗口。
  - **姿态门控 `ref_skip`**：`skip_gate = exp(-e_tilt² / 0.25)`，站立跟踪开启、摔倒趴地自动归零释放起身自由度。
  - **优化器与三路 EMA**：`M3` 与 `M4` 使用 **Muon（`wd=0.1`）**；`M2` 使用低 LR **AdamW（`1e-5 → 1e-7`，无 EMA）**；`M6/M8/M9/M10` 使用 **FlatAdam（`3e-4`）**；Actor 使用 Polyak EMA（`0.995`），BFM/Critics 使用 Target EMA（`0.995`），**世界模型 `M4` 严禁慢速 EMA**，改用 `wm_guard = 5`。
  - **混合精度**：网络使用 `bf16`，物理与 `SE(2)` 刚体积分强制 `fp32`。

## 3. 数据与外部资产规范

- 外部数据（`/data/kk/data`、`/data/kk/wammimic/runs/...`、`/data/kk/P-BFM` 等）**严格只读挂载**，禁止原地修改。
- 基底 G1 50 Hz NPZ 严格使用 **100% 真实动捕数据（严禁使用合成动作与伪造物体轨迹）**：复用已校验的 `bones-seed`、`LAFAN1`、`MotionDecode`、`seed_flips`、`neutral_recovery`，引入开源 **`omniretarget/OmniRetarget_Dataset`**（原生 G1 29-DoF 真实 `robot-object` / `robot-terrain` / `robot-object-terrain`），并对真实动捕库执行 **PartyMimic 自动接触地形反推（`bemimic/data/terrain_infer.py`，最多 16 静态盒 + 无穿模物理自检）**，产物统一落盘至 `runs/data_g1_v1/` 并附带 `manifest.json`、`inferred_terrain_boxes.npz` 与 SHA256。
- 纯运动/舞蹈/翻滚数据必须对 `s^inter (27D)` 严格零填充；搬运交互数据仅对含真实配对 7D 物体位姿的轨迹（如 `OmniRetarget_Dataset`）填报 `s^obj (19D)` 与 `s^con (8D)`。

## 4. 运行环境、硬件与纪律要求

- **运行时**：只读复用宿主机容器镜像 `blinkmorphmimic:train-warp-workspace-20261121`（内置 PyTorch 2.11+cu130、MuJoCo 3.11、`mujoco_warp 3.11`、`mjlab`、`onnx`），所有核心源码均独立维护在 `/data/kk/BeMimic/bemimic`。
- **算力策略**：主线训练严格使用 **2× RTX 4090（24 GB）**（推荐 `--pipeline` 异步双卡：卡 0 仿真+深度采集，卡 1 模型与回放更新），默认 `num_envs = 2048` 避免 Warp 预热 OOM。
- **核心评估口径**：主对照直接采用 **BFM 系列（P-BFM / I-BFM / BeJEPA）**与 **Mimic 系列（BlinkMorphMimic / PartyMimic）**公开论文数据及本地同协议指标，核心展示：① 相对 BFM 的收敛速度与高难动作精度；② 相对 Mimic 的 2000 N 击倒恢复与跨地形任务恢复稳定性。报告结果时须明确数据划分、权重类型（EMA vs 非 EMA）与运行目录。
- **仓库纪律**：
  - **严禁使用 `git commit` 提交代码**（也不要擅自执行 `git push`）。
  - **不使用 `superpowers` 插件**。
  - 修改核心模块后，在容器环境中运行 `python -m pytest tests/` 验证对应回归用例后再启动长训。
