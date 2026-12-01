"""Published paper baselines (P-BFM, I-BFM, BeJEPA, BlinkMorphMimic, PartyMimic) & comparison table."""

from __future__ import annotations

from typing import Any


PUBLISHED_BASELINES: dict[str, dict[str, Any]] = {
    "P-BFM (arXiv:2610.15833, Model-Free)": {
        "family": "BFM",
        "train_compute": "8x GPU, 192M env steps (LaFAN-only + 7 terrains)",
        "control_hz": "50 Hz (depth 8x18x32)",
        "capabilities": "Terrain locomotion/tracking/goal/reward; no backflip/box-carry",
        "key_metric_ref": "192M steps to converge; zero-shot G1 terrain adaptation",
    },
    "I-BFM (LOGO + Interaction BFM, Model-Free)": {
        "family": "BFM",
        "train_compute": "Multi-GPU Model-Free unsupervised RL (>150M steps)",
        "control_hz": "50 Hz",
        "capabilities": "Fall recovery + object carrying; LOGO ablation 51.0% -> 94.3%; 2000N SR-R 89.3%",
        "key_metric_ref": "2000N knockdown resume SR-R = 89.3%; no high-dynamic backflip",
    },
    "BeJEPA (Spherical Successor, H=1)": {
        "family": "BFM",
        "train_compute": "Model-Free / H=1 latent successor",
        "control_hz": "50 Hz",
        "capabilities": "Spherical successor zero-shot goals; slower high-dynamic lock-in",
        "key_metric_ref": "H=1 lacks multi-step BPTT phase lock",
    },
    "BlinkMorphMimic (Local G1 40k EMA, Model-Based Mimic)": {
        "family": "Mimic",
        "train_compute": "3x 4090 (1 GPU/robot), 40k iters, 2048 envs (~160M steps/robot)",
        "control_hz": "50 Hz (flat ground, state-only)",
        "capabilities": "Motion G1 val Survival 99.47%, Norm Return 0.9235; flat ground only, fall terminates",
        "key_metric_ref": "High tracking accuracy, but NO 3D terrain depth / box-carry / 2000N fall-resume",
    },
    "PartyMimic (Semi-Implicit WM + Muon)": {
        "family": "Mimic",
        "train_compute": "Single/Dual GPU, 30k-320k iters (minute-to-hour scale)",
        "control_hz": "50 Hz (flat ground)",
        "capabilities": "Fast model-based convergence & acrobatics; pure tracker terminates on fall",
        "key_metric_ref": "Fast convergence, lacks BFM long-horizon recovery & 3D perception",
    },
}


def format_comparison_markdown(
    eval_results: dict[str, Any],
    latency_ms: float | None = None,
    wall_clock_min: float | None = None,
) -> str:
    """Generate structured Markdown report comparing BeMimic against BFM and Mimic paper baselines."""
    sk = eval_results.get("skills", {})
    rec = eval_results.get("recovery_stress", {})
    env_m = eval_results.get("total_env_steps", 0) / 1.0e6
    step = eval_results.get("step", 0)

    lines = [
        f"# BeMimic G1 多技能闭环评估与论文基线对比报告",
        "",
        f"- **检查点**：`{eval_results.get('checkpoint', 'N/A')}`（Iter `{step}`，累计 `{env_m:.2f}M` 环境步，权重：`{eval_results.get('weight_type', 'EMA')}`，划分：`{eval_results.get('split', 'val')}`）",
        f"- **硬件与精度**：2× RTX 4090（`--pipeline` 异步双卡），Step-0 实时 `8×18×32` 深度联合训练，零特权部署热路径评估",
    ]
    if wall_clock_min is not None:
        lines.append(f"- **训练墙钟耗时**：`{wall_clock_min:.1f} min`")
    if latency_ms is not None:
        lines.append(f"- **热路径 (M1+M2+M3) FP16 推理延迟**：`{latency_ms:.2f} ms`（50 Hz / 20 ms 预算占用 `{latency_ms/20.0*100:.1f}%`）")

    lines += [
        "",
        "## 1. BeMimic 五大核心技能留出集表现（纯部署热路径，零特权）",
        "",
        "| 技能桶 | 无极端故障率 ↑ | 严格直立完成率 ↑ | 直立占比 ↑ | 平均 `r_MB` ↑ | MPJPE (m) ↓ | 最大足底离地 / 抬升 (m) | 交互专项指标 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in ("loco_dance", "flip", "climb", "carry", "recovery"):
        if name not in sk:
            continue
        r = sk[name]
        extra = "-"
        if name == "carry":
            extra = f"grasp={r.get('grasp_ratio', 0)*100:.1f}%, Δobj={r.get('obj_progress_m', 0):.2f}m"
        elif name == "flip":
            extra = f"clearance={r['max_foot_clearance_m']:.2f}m"
        elif name == "climb":
            extra = f"elev_gain={r['max_elevation_gain_m']:.2f}m"
        lines.append(
            f"| `{name}` | {r['survival_no_extreme']*100:.1f}% | {r['strict_upright_survival']*100:.1f}% | "
            f"{r['upright_ratio']*100:.1f}% | {r['mean_r_mb']:.3f} | {r['mpjpe_m']:.3f} | "
            f"{r['max_foot_clearance_m']:.2f} / {r['max_elevation_gain_m']:.2f} | {extra} |"
        )

    lines += [
        "",
        "## 2. 抗击倒与倒地自愈压力测试（对比 Mimic 与 I-BFM）",
        "",
        "| 压力测试项 | BeMimic (实测) | BlinkMorphMimic / 纯 Mimic 论文口径 | I-BFM 论文口径 |",
        "| --- | ---: | --- | --- |",
        f"| 2000 N × 0.3 s 击倒扰动比例 | {rec.get('knockdown_2000N_perturbed_ratio', 0)*100:.1f}% | 击倒即触发跌倒提前终止 | 全流形不终止 |",
        f"| 2000 N 击倒后 5 s 恢复续干活 (`SR-R`) | **{rec.get('knockdown_2000N_SR_R', 0)*100:.1f}%** | ~0%（需外部重置或无长程回位） | 89.3%（无空翻/深度地形） |",
        f"| 击倒恢复末段追踪回报 `r_MB` | {rec.get('knockdown_resumed_r_mb', 0):.3f} | N/A | N/A |",
        f"| 随机地面躺卧初始化 → 连续站稳 3 s | **{rec.get('lying_init_3s_hold_SR', 0)*100:.1f}%** | 仅限预录起身轨迹回放 | 支持 |",
        "",
        "## 3. 相对 BFM 系列与 Mimic 系列的综合论文基线对比",
        "",
        "| 方法 | 类别 | 训练预算 / 样本效率 | 感知与地形 | 动作精确度（跳舞/空翻） | 搬运 & 倒地恢复 |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| **BeMimic (本项目)** | **Step-0 WM+BFM** | **2× 4090, {env_m:.1f}M steps** | Step-0 8×18×32 深度 + 7 类 3D 地形 | 支持舞蹈/后空翻（`r_MB={sk.get('loco_dance',{}).get('mean_r_mb',0):.3f}` / `flip={sk.get('flip',{}).get('mean_r_mb',0):.3f}`） | 27D `s^inter` 搬箱 + 2000N `SR-R={rec.get('knockdown_2000N_SR_R',0)*100:.1f}%` |",
        "| **P-BFM** (arXiv:2610.15833) | Model-Free BFM | 8× GPU, **192M steps** | 8×18×32 深度 + 7 类地形 | LaFAN 追踪（无高难后空翻） | 无物体搬运槽位 |",
        "| **I-BFM** | Model-Free BFM | 多卡 Model-Free (>150M steps) | 平面/交互为主 | 无高动态后空翻 | LOGO 94.3%, 2000N SR-R 89.3% |",
        "| **BlinkMorphMimic** (本地 G1 40k) | Model-Based Mimic | 单机 40k iters (~160M steps) | 无深度/无 3D 地形 | G1 Motion Survival 99.47% / Return 0.9235 | 无搬箱，普通跌倒硬终止 |",
        "| **PartyMimic** | Model-Based Mimic | 单/双卡快速收敛 | 无深度/无 3D 地形 | 高精舞蹈/特技追踪 | 纯跟踪器无长程倒地续干活 |",
    ]
    return "\n".join(lines) + "\n"
