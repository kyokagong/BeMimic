"""Hot-path (M1 + M2 + M3_ema) FP16 ONNX export and 50 Hz latency verification."""

from __future__ import annotations

from pathlib import Path
import time

import torch
import torch.nn as nn

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.models import BeMimicSystem


class BeMimicDeployHotPath(nn.Module):
    """Single-graph 50 Hz deploy policy combining M1 + M2 + LOGO + M3 (+ gated ref_skip)."""

    def __init__(self, m1: nn.Module, m2: nn.Module, m3: nn.Module, use_logo: bool = True) -> None:
        super().__init__()
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.use_logo = use_logo

    def forward(
        self,
        depth_8f: torch.Tensor,
        lidar_103: torch.Tensor,
        o_t: torch.Tensor,
        o_hist: torch.Tensor,
        s_inter: torch.Tensor,
        x_ref_loc: torch.Tensor,
        x_ref_goal: torch.Tensor,
        e_err: torch.Tensor,
        e_tilt: torch.Tensor,
        q_ref_skip: torch.Tensor,
    ) -> torch.Tensor:
        h_env, v_hat, z_tilde = self.m1(depth_8f, lidar_103, o_t, s_inter, 0.0)
        z_loc = self.m2(x_ref_loc)
        z_gol = self.m2(x_ref_goal)
        m_loc, m_gol = self.m2.compute_logo_pair(z_tilde, z_loc, z_gol, use_logo=self.use_logo)
        tau_cmd = torch.where(
            e_tilt > 0.70,
            torch.ones_like(e_tilt),
            torch.zeros_like(e_tilt),
        ).unsqueeze(-1)
        return self.m3(o_hist, h_env, v_hat, s_inter, o_t, m_loc, m_gol, e_err, e_tilt, q_ref_skip, tau_cmd=tau_cmd)


def export_and_benchmark_hotpath(
    cfg: BeMimicConfig,
    ckpt_path: str | Path,
    onnx_out: str | Path,
    device: str = "cuda:0",
    bench_iters: int = 200,
) -> dict[str, float]:
    """Export M1+M2+M3 EMA hot-path to ONNX and benchmark single-sample GPU FP16 latency."""
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    system = BeMimicSystem(cfg.model).to(dev).eval()
    system.load_state_dict(ckpt["system"])
    ema = ThreeWayEMA(system, cfg.optim).to(dev).eval()
    ema.load_state_dict(ckpt["ema"])

    hot = BeMimicDeployHotPath(ema.m1_perc_ema, system.m2_task, ema.m3_actor_ema, cfg.model.use_logo).to(dev).eval()
    m = cfg.model
    dummy = (
        torch.zeros(1, m.depth_frames, m.depth_height, m.depth_width, device=dev),
        torch.zeros(1, m.lidar_dim, device=dev),
        torch.zeros(1, m.proprio_step_dim, device=dev),
        torch.zeros(1, m.proprio_hist_dim, device=dev),
        torch.zeros(1, m.inter_dim, device=dev),
        torch.zeros(1, m.task_ref_dim, device=dev),
        torch.zeros(1, m.task_ref_dim, device=dev),
        torch.zeros(1, m.err_bypass_dim, device=dev),
        torch.zeros(1, device=dev),
        torch.zeros(1, m.num_joints, device=dev),
    )

    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        hot,
        dummy,
        str(out_path),
        input_names=[
            "depth_8f", "lidar_103", "o_t", "o_hist", "s_inter",
            "x_ref_loc", "x_ref_goal", "e_err", "e_tilt", "q_ref_skip",
        ],
        output_names=["action_29"],
        opset_version=17,
    )

    # Benchmark GPU FP16 inference latency (batch=1)
    hot_fp16 = hot.half()
    dummy_fp16 = tuple(t.half() for t in dummy)
    with torch.no_grad():
        for _ in range(30):
            _ = hot_fp16(*dummy_fp16)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            _ = hot_fp16(*dummy_fp16)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / bench_iters

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "deploy_params": float(sum(p.numel() for p in hot.parameters())),
        "onnx_size_mb": round(size_mb, 2),
        "fp16_gpu_latency_ms": round(dt_ms, 3),
    }
