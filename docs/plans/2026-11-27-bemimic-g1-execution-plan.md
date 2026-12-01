# BeMimic Unitree G1 仿真全栈设计与实验执行方案

> 制定日期：2026-11-27  
> 技术基准：[BeMimic 完整架构白皮书](../design/index.html)  
> 当前范围：**仅仿真 Unitree G1（29 DoF）本体**，覆盖**攀爬、跳舞、搬运、倒空翻、倒地自愈续干活**五大核心能力，从 Step-0 起开启 MuJoCo-Warp 实时 `8×18×32` 深度渲染全程联合训练。

---

## 1. 目标定义与核心验证命题

BeMimic 是面向人形全身控制的**Step-0 全程融合感知型行为世界模型**，将 P-BFM（非对称地形解耦与深度感知）、I-BFM（LOGO 黎曼超球面切空间解耦、27D 物体交互槽位与倒地自愈）、BeJEPA（纯状态球面后继）与 PartyMimic（半隐式世界模型、Muon、三路 EMA 与单循环零启动）融为统一单循环训练框架。

本项目在 G1 仿真阶段需严格验证以下两大核心命题（与 BFM/Mimic 论文公开数据及本地同协议基准对比）：

1. **相对 BFM 系列（P-BFM / I-BFM / BeJEPA）**：
   - **更快收敛（样本与算力效率）**：借助半隐式世界模型 `M4` 的 `H=16` 解析一阶梯度（BPTT）与 `k=0` 零跳 BFM 梯度高速路，在 **2× RTX 4090** 上以远低于 Model-Free P-BFM（默认 8 卡 × 1,024 envs、192M 环境步）的环境步数与墙钟时间收敛。
   - **更精确的高难动作能力**：通过姿态门控 `ref_skip`、显式 32D 误差旁路与 `k=0` Model-Based 高通锁相，同时支撑高精度舞蹈、高动态倒空翻（离地净空、整周翻转、稳态落地）与手部精细搬运。
2. **相对 Mimic 系列（BlinkMorphMimic / PartyMimic / SuperMimic）**：
   - **更稳定的任务恢复与长程自愈能力**：关闭普通倒地硬终止、引入 `M6` 球面后继 + `LOGO` 切空间双度量（`m_local, m_goal`）+ 姿态门控 `ref_skip` 倒地释放 + `M8/M9` CPR 起身先验，在遭受 **2000 N × 0.3 s 随机击倒冲击**或跨地形绊倒/箱体脱手后，自主完成“撑地爬起 → 转向重定位 → 续做原任务”闭环。

---

## 2. 训练资源评估与 2× RTX 4090 调度架构

### 2.1 宿主机资源基线

| 资源项 | 实测规格 | 备注 |
| --- | --- | --- |
| GPU | 4× NVIDIA GeForce RTX 4090（24 GB/卡，CUDA 13.0） | **主线严格使用 2 张 4090（如 GPU 0 + GPU 1）** |
| CPU / 内存 | AMD EPYC 7K62（48C / 96T），125 GiB RAM（可用 ~62 GiB） | 满足异步数据预处理与多线程日志/评测 |
| 磁盘 | `/data` 剩余 ~843 GB | 足够容纳补充 G1 NPZ、Replay 缓存与检查点 |
| 运行时镜像 | `blinkmorphmimic:train-warp-workspace-20261121`（只读复用） | 内置 Python 3.12、PyTorch 2.11+cu130、MuJoCo 3.11、`mujoco_warp 3.11`、`mjlab`、`onnx`、`scipy` |

### 2.2 两卡是否满足要求的定量核算

主线采用 **BeMimic-Base（训练期 M1–M10 共 25.66M 参数，部署热路径 M1+M2+M3 共 7.99M 参数，EMA 影子权重 20.49M）**，并按要求从 **Step-0 起开启实时 `8×18×32` MuJoCo-Warp 射线深度渲染**：

| 显存占用项 | 单卡 2048 envs（含实时深度） | **双卡 `--pipeline`（推荐主线，2048~3072 envs）** |
| --- | --- | --- |
| **GPU 0（仿真 + 实时深度 + 采集）** | 合并于单卡 | MuJoCo-Warp 物理 + 3D 地形/箱体（~3.5–5.5 GB）+ 实时 `36×64→18×32` 射线深度渲染与 8 帧滑窗缓冲（~3.0–4.5 GB）+ Actor EMA 推理（~0.3 GB）≈ **7.5–10.5 GB / 24 GB** |
| **GPU 1（WM + BFM + Actor + 评论家更新）** | 合并于单卡 | M1–M10 权重 + Muon/FlatAdam 状态 + 三路 EMA（~0.6 GB）+ BF16/uint8 压缩 Replay Buffer（2M–4M 步，~3.5–5.0 GB）+ `H=16` BPTT 激活（~4.9 GB）+ M1 深度蒸馏 batch（~1.5 GB）≈ **11.0–13.0 GB / 24 GB** |
| **综合结论** | ~18.5–22.5 GB（接近 24 GB 上限，4096 envs 曾触发本机 Warp 预热 OOM） | **双卡 `--pipeline` 每卡仅占 ~45%–55% 显存，余量充裕且仿真采集与梯度更新流水线重叠** |

> **关键工程守则**：
> 1. 结合本机 MuJoCo-Warp 历史实测（4096 envs 触发 Warp CUDA Graph 预热 OOM，2048 envs 稳定），默认以 **`num_envs = 2048`** 起步，实测 VRAM 与吞吐后再决定是否扩至 3072。
> 2. 回放池中深度图按 `uint8` 仅存**单帧 `18×32`**（576 B/步），采样时按 `sampled_ages = [35, 30, 25, 20, 15, 10, 5, 0]` 重建 8 帧时序栈，可将 4M 步深度回放显存压至 ~2.3 GB。
> 3. 混合精度采用 `bf16` 前向/反向，**半隐式物理状态积分与 `SE(2)` 刚体位姿积分强制 `fp32`**。

---

## 3. 项目目录结构与模块职责

严格遵循 `docs` / `bemimic` / `scripts` 主结构（配套 `tests/` 与运行时输出 `runs/`）：

```text
/data/kk/BeMimic/
├── AGENTS.md                         # 项目核心规范与运行守则
├── pyproject.toml                    # 包元数据与测试配置（复用容器内 PyTorch/Warp/MJLab）
├── docs/
│   ├── design/index.html             # 架构白皮书（权威设计规格）
│   └── plans/
│       └── 2026-11-27-bemimic-g1-execution-plan.md  # 本执行方案
├── bemimic/                          # Python 核心代码包
│   ├── config/
│   │   ├── schema.py                 # Base / Large 网络、环境、训练与评估配置 dataclass
│   │   └── presets.py                # bemimic_base_2gpu / smoke / ablation 预设
│   ├── data/
│   │   ├── schema.py                 # 统一 50 Hz G1 NPZ + 交互槽位 + 地形元数据协议
│   │   ├── catalog.py                # 现有库盘点、Skill 分桶（climb/dance/carry/flip/getup/loco）
│   │   ├── retarget_miner.py         # 从 bones-seed / MotionDecode / LAFAN1 定向深挖与补全 G1 NPZ
│   │   ├── synth_tasks.py            # 程序化爬台轨迹、搬箱交互 s^inter(27D) 与起身窗口生成
│   │   └── motion_bank.py            # GPU 驻留高速动作库、混合采样器（常规+攀爬+翻滚+搬运+起身）
│   ├── envs/
│   │   ├── g1_constants.py           # Unitree G1 29-DoF 关节、14 连杆、脚部碰撞与 PD 参数契约
│   │   ├── terrains.py               # 7+ 类 MuJoCo 3D 地形课程（平地/楼梯/斜坡/可攀爬高台/乱石/沟壑）
│   │   ├── objects.py                # 刚体搬运箱体生成、随机质量/摩擦/尺寸与 27D s^inter 计算
│   │   ├── depth_sensor.py           # MuJoCo-Warp 实时 36×64→18×32 射线深度 + 8 帧滑窗 + 相机噪声/延迟
│   │   ├── rewards.py                # MB 跟踪奖励 + 6 维 AUX 物理安全惩罚（含 c_impact / c_stumble）
│   │   └── g1_warp_env.py            # 向量化 G1 MuJoCo-Warp 环境（含 25% 躺卧重置、2000N 击倒断点、禁用倒地硬终止）
│   ├── models/
│   │   ├── blocks.py                 # Pre-LN ResMLP(Mish)、SiLU+LN MLP、球面投影与 LOGO 对数映射 LogMap
│   │   ├── perception.py             # M1: Depth CNN+GRU + LiDAR MLP + 速度头 + ObsZ 锚点头 (0.48M)
│   │   ├── task_encoder.py           # M2: 地形无关球面任务编码器 E_φ (1.28M / 6.77M)
│   │   ├── actor.py                  # M3: 双分支 Actor π_θ + 姿态门控 ref_skip (6.23M / 31.34M)
│   │   ├── world_model.py            # M4: 半隐式世界模型 f_ω (w=0.625) + 极端终止 d̂ + SE(2) 解析积分 (2.68M)
│   │   ├── privileged.py             # M5: 特权地形与物理编码器 E_ω^priv (0.07M)
│   │   ├── successor.py              # M6: Step-0 2× 悲观集成 BFM 后继引擎 S_ξ (9.87M) + M7 几何读出头 (0.17M)
│   │   └── critics.py                # M8 CPR 判别器 (0.49M) + M9 Q_CPR (2.20M) + M10 Q_AUX (2.20M)
│   ├── algo/
│   │   ├── optimizers.py             # Muon (Newton-Schulz 正交化, wd=0.1) + FlatAdam + 低 LR AdamW 路由
│   │   ├── ema.py                    # 三路差异化 EMA（Actor Polyak / Target EMA / WM 禁慢 EMA）
│   │   ├── replay.py                 # GPU 环形回放池（含 uint8 单帧深度、impact_break 断点屏蔽、50% 左右镜像）
│   │   ├── objectives.py             # Step-0 全程融合目标、LOGO 4:3 正则、WGAN-GP、双滑动标准差归一、护栏
│   │   ├── trainer.py                # 单循环零启动训练器（Phase 0/1/2 软门控，支持单卡与双卡 --pipeline）
│   │   └── pipeline_2gpu.py          # 2×4090 异步双卡流水线（GPU0 仿真采集 ↔ GPU1 梯度更新）
│   ├── eval/
│   │   ├── skill_suites.py           # 五大能力独立闭环评测（攀爬/跳舞/搬运/倒空翻/2000N 击倒恢复）
│   │   ├── paper_benchmarks.py       # 与 P-BFM / I-BFM / BeJEPA / BlinkMorphMimic / PartyMimic 论文指标汇总对比
│   │   └── export_onnx.py            # 热路径 M1+M2+M3 FP16 ONNX 导出与 50 Hz 延迟验证
│   └── utils/
│       ├── math3d.py                 # 四元数 wxyz、6D 旋转、so3_log、航向局部系与左右镜像映射
│       └── running_stats.py          # GPU 无同步滑动均值/标准差与护栏统计
├── scripts/
│   ├── prepare_g1_dataset.py         # 数据盘点、定向深挖补全、技能分桶与 manifest 生成
│   ├── bench_env_2gpu.py             # MuJoCo-Warp 地形+箱体+实时深度 2×4090 显存与 FPS 压测
│   ├── train_bemimic.py              # 主训练入口（支持 --mode single / pipeline2gpu / ablation）
│   ├── eval_bemimic.py               # 五大技能评测 + 基线对比报告生成
│   └── run_in_docker.sh              # 统一容器启动封装（只读挂载外部数据，绑定指定双卡）
└── tests/
    ├── test_models_params.py         # M1–M10 维度与精确参数量核对
    ├── test_logo_and_math.py         # LOGO 切空间、门控 ref_skip、SE(2) 积分与镜像对称单元测试
    ├── test_replay_and_guards.py     # 冲击断点屏蔽、k=8 无冲击窗口、wm_guard/v_guard 测试
    └── test_env_warp_smoke.py        # 容器 GPU 下地形/箱体/深度/2000N 击倒环境冒烟测试
```

---

## 4. 数据盘点、缺口补齐与多技能配比方案

所有外部原始数据（`/data/kk/data`、`/data/kk/wammimic/runs/...`）均**严格只读挂载**；BeMimic 派生清单与新增 G1 50 Hz NPZ 统一输出至 `/data/kk/BeMimic/runs/data_g1_v1/`。

### 4.1 现有 G1 资产与定向深挖补齐策略

| 技能维度 | 已有可直接复用资产（50 Hz G1 NPZ） | 本项目补齐方案（定向深挖 + 程序化合成） |
| --- | --- | --- |
| **基础运动 & 跳舞** | 基底 11,550 条中的 `bones-seed` (11,006)、`LAFAN1` `dance1/2`、`MotionDecode` `dance` (5) | 按 `seed_metadata_v004.csv` 与 clip 名称建立 `dance` / `locomotion` 独立标签桶，保证高表现力舞蹈（旋转、跨步、挥臂）采样权重不被常规行走稀释 |
| **倒空翻 / 高动态特技** | `seed_flips`（4 train / 2 val，已验证的 G1 后空翻）+ `MotionDecode` `flip` (4) + `LAFAN1` `jumps1` | ① 从 `/data/kk/data/bones-seed-human` 中筛选 `backflip`(30) / `flip`(272) / `vault`(30) 并通过 G1 运动学重定向补入；② 参照 `flip-windows` 为所有翻滚动作自动标注起跳-滞空-落地关键窗，提升高空翻采样密度 |
| **3D 地形 & 攀爬** | `MotionDecode` `climb`(6)/`stair`(4)；`bones-seed` 元数据含 `climb`(3,726)/`stair`(138) | ① **MuJoCo-Warp 7+ 类地形课程**：平地、斜坡(5°–20°)、上下楼梯(10–20 cm)、**高台/箱体攀爬(20–55 cm，支持手脚并用登台)**、乱石起伏(2–6 cm)、跨沟(20–50 cm)；② 定向筛取 `bones-seed` + `MotionDecode` 攀爬/跨步轨迹，并在仿真中自动配对台阶/高台高度生成地形爬升参考窗 |
| **搬运（物体交互）** | `MotionDecode` `carry`(16)/`lift`(7)/`box`(10)；`unifolm_wbt_raw` G1 全身搬运；`bones-seed` `carry`(990)/`box`(4,132) | ① 在仿真中为搬运回合动态生成可交互刚体箱体（质量 1–8 kg、尺寸 0.22–0.40 m、摩擦 0.4–1.0），每步实时计算精确 27D 耦合交互槽位 `s^inter = [s^obj(19D), s^con(8D)]`；② 筛选并合成“走近 → 下蹲/弯腰抱箱 → 抬起行走（含跨越台阶）→ 放置目标点”完整交互轨迹；③ 纯运动/翻滚/舞蹈回合 `s^inter` 严格置零 |
| **摔倒站起 & 抗扰自愈** | `LAFAN1` `fallAndGetUp1/2/3` + `neutral_recovery` G1 起身窗（18 躺 / 11 坐 / 10 半蹲） | ① 从 `bones-seed` 补筛 `fall`(282) / `get_up`(44) 扩充 **M8 CPR 起身正样本库**；② 仿真关闭普通倒地硬终止，注入 **25% 地面仰卧/俯卧/侧卧初始化** + **Phase 2 随机 2000 N × 0.3 s 躯干击倒冲击**（冲击帧标 `impact_break=1`，严禁进入 WM `k=8` 拟合窗口） |

### 4.2 统一动作与任务采样混合配比（单循环共进化）

- **常规运动与舞蹈（30%）**：覆盖 `bones-seed` + `LAFAN1` + `MotionDecode`，带在线失败率/误差自适应优先级（上限 8×）。
- **高动态特技与倒空翻（15%）**：聚焦 `seed_flips` + 新增 `backflip/flip/vault` 起跳-滞空窗口。
- **地形与高台攀爬（20%）**：在 7+ 类 3D 地形上执行跨越、上下楼与手脚并用高台攀爬（任务输入 50% H 帧轨迹 / 50% 单帧目标点）。
- **物体搬运交互（15%）**：激活刚体箱体与 27D `s^inter` 槽位（含平地搬运与跨台阶搬运）。
- **摔倒站起与倒地续干活（20%）**：25% 躺卧初始化 + 起身窗口 + Phase 2 随机 2000 N 击倒后继续跟踪/搬运目标。

---

## 5. 网络与算法精确实现规格（对齐 `docs/design/index.html`）

### 5.1 10 大网络模块与精确张量/参数量验收目标（BeMimic-Base）

| 模块 | 输入 → 输出 | 核心拓扑 | Base 目标参数 | 优化器与 EMA |
| --- | --- | --- | ---: | --- |
| **M1** `E_η`（深度+LiDAR+速度+ObsZ） | `Depth(8×18×32)` + `LiDAR(103)` + `o_t^p(99)` + `s^inter(27)` → `h^env(128)` + `v̂(3)` + `z̃_t(256)` | 3层CNN + GRU(128) + LiDAR MLP(103→128→128) + 融合(256→128) + Vel(227→256→128→3) + ObsZ(254→256→256) | **~0.48 M** | AdamW (`3e-4`)，轻 EMA `0.99` |
| **M2** `E_φ` + LOGO | `x_ref(187D = 160本体+27交互，无地形)` → `z(256D, ‖z‖=16)` → `(m_loc, m_goal)` | Pre-LN ResMLP (Mish): `187→512 + 4×Res(512)→256` + ℓ₂ Norm(16) + 解析 `LogMap` | **~1.28 M** | 低 LR AdamW (`1e-5→1e-7`)，无 EMA |
| **M3** Actor `π_θ` | 分支1(`1180D`) + 分支2(`643D`) → `Δa_t(29D)` + `gate·ref_skip` | 双分支 `[512,512]→1024 + 4×Res(1024)→29` | **~6.23 M** | **Muon (`wd=0.1, 2e-4`)** + Polyak EMA `0.995` |
| **M4** 半隐式 WM `f_ω + d_ω` | `[x(155), s^inter(27), a_t, a_{t-1}(58), m(99), ξ(41)]=380D` → `Δ(182D)` + `d̂(1D)` | 3层 `380→1024→1024→1024→(182,1)` (SiLU+LN) + 梯形漂移 `w=0.625` + `SE(2)` 解析积分 | **~2.68 M** | **Muon (`wd=0.1, 2e-4`)**，**禁慢 EMA**，`wm_guard=5` |
| **M5** 特权编码 `E_ω^priv` | `[m(99), v_sim(3), ξ(41)]=143D` → `h^priv(128D)` | `143→256→128` (SiLU+LN) | **~0.07 M** | FlatAdam (`3e-4`)，无 EMA |
| **M6** BFM 后继 `S_ξ` (2×) | 流1 `[z, h^priv](384)` + 流2 `[z, z_g](512)` → `z_sf(256)` ×2 | 2成员双流 Pre-LN ResMLP `[512,512]→1024 + 4×Res(1024)→256` | **~9.87 M** | FlatAdam (`3e-4`) + Target EMA `0.995` |
| **M7** 几何读出头 | `z_t(256)` → 腕部 `30D`；`sg[z_t]` → 根 `4D` | `256→256→256→30` & `256→128→4` | **~0.17 M** | FlatAdam (`3e-4`)，无 EMA |
| **M8** CPR 判别器 `D_χ` | `[x(155), s^inter(27), z(256)]=438D` → `logit(1)` | `438→512→512→1` (LN+SiLU + WGAN-GP `λ=10`) | **~0.49 M** | FlatAdam (`3e-4`)，无 EMA |
| **M9** `Q_CPR` (2×) | `[x(155), s^inter(27), h^priv(128), a(29), z_g(256)]=595D` → `Q(1)` ×2 | 2成员 `595→512 + 3×Res(512)→1` + `v_clip_raw` | **~2.20 M** | FlatAdam (`3e-4`) + Target EMA `0.995` |
| **M10** `Q_AUX` (2×) | 同 M9 `595D` → `Q(1)` ×2 | 同 M9 + 6维安全惩罚 + `v_clip_raw` + `v_guard=5` | **~2.20 M** | FlatAdam (`3e-4`) + Target EMA `0.995` |

> **关键防坑点（必须代码级硬编码校验）**：
> - **LOGO 切空间对数映射**：`Log_{z}(z*) = r * arccos(clamp(<z, z*>/r², -1+ε, 1-ε)) * (z* - (<z,z*>/r²)z) / (‖·‖ + ε)`，`r = 16.0`，严防共线点 `arccos` 梯度 `NaN`。
> - **姿态门控 `ref_skip`**：`skip_gate = exp(-e_tilt² / 0.25)`，其中 `e_tilt` 为机体系投影重力与竖直方向夹角（rad）；正常直立时 `skip_gate ≈ 1`，摔倒趴地时 `skip_gate → 0` 彻底释放起身自由度。
> - **Step-0 实时深度蒸馏与防特权泄漏**：采集端与推理评测端 M3 消费 M1 实时输出 `(h^env, sg[v̂], z̃_t)`；训练期前 200 步软热身可按线性退火比例将 M3 感知输入从 `h^priv` 平滑过渡到 `h^env`（或从 Step-0 起叠加 25% 模态 Dropout 的 `h^env` 与 `h^priv` 对齐蒸馏），保证评测 100% 零特权。

---

## 6. 分阶段里程碑与实验对比计划

### 6.1 工程实施里程碑

| 阶段 | 核心交付物 | 验收标准（Exit Gate） |
| --- | --- | --- |
| **M0：规划与基础骨架** | `docs/plans/`、`AGENTS.md`、`bemimic/` 包结构、`tests/` 数学与参数测试 | `pytest` 全绿；Base 参数精确核对至 `~25.66M`（部署 `~7.99M`） |
| **M1：多技能数据管线** | `scripts/prepare_g1_dataset.py` + `runs/data_g1_v1/` | 完整生成覆盖 `climb / dance / carry / flip / getup / loco` 的训练/验证划分、SHA256 清单与起身/空翻窗口 |
| **M2：MuJoCo-Warp 感知环境** | `bemimic/envs/`（7+ 地形、刚体箱子、实时 `8×18×32` 射线深度、2000N 击倒） | `bench_env_2gpu.py` 通过：2×4090 稳定运行 `num_envs=2048`，深度渲染+物理步频达标、零 NaN、显存留足余量 |
| **M3：Step-0 单循环训练器** | `bemimic/models/` + `bemimic/algo/`（含双卡 `--pipeline`） | 500-iter 端到端 Smoke：WM 误差下降、BFM TD 稳定、M1 深度蒸馏误差下降、无 `NaN`/护栏失控 |
| **M4：主线训练（2×4090）** | BeMimic-Base 完整主线训练（Phase 0: 0–200，Phase 1: 200–30k，Phase 2: 30k–100k+） | 收敛曲线平滑、留出动作追踪达标、2000N 击倒自愈与攀爬/搬运/空翻均跑通 |
| **M5：核心消融与论文对比** | 4 组关键消融（每组快跑同预算步数）+ 5 大技能闭环评测 + 论文基线对比报告 | 输出完整量化对比表、评估 JSON/Markdown 报告及 FP16 ONNX 导出验证 |

### 6.2 核心对比基准与评价指标（对比公开论文数据）

根据确认，**基线对比直接采用公开论文数据与本地已有 G1 留出指标**，所有指标必须显式区分评估范围与数据划分：

| 对比维度 | 对比对象（论文基准） | 核心量化指标 | BeMimic 预期优势 |
| --- | --- | --- | --- |
| **收敛速度与算力效率** | **P-BFM**（arXiv:2610.15833：8×GPU、192M 环境步）、**I-BFM**（Model-Free 无监督预训练）、**BeJEPA** | 到达同等追踪 Survival / 误差所需的**环境总步数（Env Steps）**与 **GPU-Hours** | 依托 M4 半隐式 WM + Step-0 BFM 梯度高速路，实现**数量级样本效率提升**，2×4090 可完成全技能训练 |
| **高精度与高难动作** | **P-BFM**（平地/地形 LAFAN1 追踪）、**BlinkMorphMimic**（本地 G1 40k：Motion Survival `99.47%` / Return `0.9235`）、**PartyMimic** | 留出集 **Survival ↑**、**归一化回报 ↑**、**MPJPE / 腕踝位姿误差 ↓**、倒空翻**最大离地高度 / 整周翻转完成率 / 稳态落地率**、推理延迟（目标 `<5 ms`） | 保持 Mimic 级毫米/厘米追踪精度与倒空翻爆发力，同时显著优于纯 Model-Free BFM 的高动态相位精度 |
| **任务恢复与鲁棒性** | **I-BFM**（论文 2000N 击倒恢复干活 `89.3%`，LOGO 消融 `51.0% → 94.3%`）、**BlinkMorphMimic / SuperMimic**（纯跟踪器摔倒后提前终止或卡死） | **SR-R（2000N×0.3s 击倒后 5 秒内爬起并续完成原任务成功率）**、**躺/坐/半蹲起身 3 秒站稳成功率**、**攀爬高台登顶率**、**搬箱目标送达率（含受扰重拾）** | 相对纯 Mimic 获得质变的倒地自愈与扰动续干活能力；在实时 50 Hz 闭环下追平或逼近 I-BFM 恢复率并叠加攀爬+倒空翻 |

### 6.3 必跑四组消融验证（按预算精简步数同种子对比）

1. **Step-0 BFM vs. Tail-Only BFM vs. H=1**：验证全时域 `k=0..H-1` 注入对相位滞后（Lag）与回位率的影响。
2. **LOGO + 姿态门控 `ref_skip` vs. 均值 `z` + 硬 `ref_skip`**：验证 2000 N 击倒后倒地爬起续干活成功率（SR-R）。
3. **步间衰减 `λ=0.80` vs. 等权 `λ=1.00`**：验证长程训练中远端 WM OOD 误差是否被 `λ·L_f < 1` 封顶。
4. **Muon（Actor+WM） vs. 全 AdamW**：验证稀有高难动作（倒空翻、攀爬、搬箱）留出集精度与收敛速度。

---

## 7. 风险预案与工程护栏

| 风险项 | 触发征兆 | 缓解与兜底方案 |
| --- | --- | --- |
| **MuJoCo-Warp 实时深度渲染 OOM 或过慢** | GPU 0 显存 > 20 GB 或采集 FPS < 10k steps/s | ① 先将 `num_envs` 设为 2048（必要时 1024）并在 `mjw.rays` 中仅对地形/箱体碰撞组投射射线（跳过机器人自碰撞细网格）；② 按 `depth_contract.json` 每 5 个控制步更新一次深度帧（10 Hz 采样填充 8 帧滑窗，完全符合 0.7 s 跨度，计算量降 5×） |
| **2000 N 击倒冲击污染世界模型 M4** | `loss_wm` 周期性尖峰、想象轨迹发散 | 强制维护 `impact_break` 掩码，采样 `k=8` 自回归窗口时跳过任何含冲击或重置边界的切片，并启用 `wm_guard=5` 零同步跳过 |
| **M2 球面表征塌缩或漂移** | `z_t` 有效秩骤降、各动作余弦相似度趋近 1 | 严格锁定 M2 低学习率（`1e-5→1e-7`）、无 EMA、保留 `1e-4·L_orth` 与 `0.05·L_wrist` 读出约束 |
| **多技能梯度相互打架（空翻 vs 搬运 vs 起身）** | 某类技能遗忘或指标震荡 | 启用 Muon 光谱正交化拉平奇异值 + 双滑动标准差归一化 + 分技能独立评估看板实时监控 |
| **版本与仓库纪律** | 误提交代码或污染只读外部数据 | 严禁执行 `git commit`；所有派生数据与训练输出仅写入 `/data/kk/BeMimic/runs/` |
