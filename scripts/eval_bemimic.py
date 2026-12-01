#!/usr/bin/env python3
"""Evaluate BeMimic checkpoint across all 5 G1 skills + 2000N knockdown + ONNX latency + paper comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bemimic.config.schema import BeMimicConfig
from bemimic.eval import (
    evaluate_checkpoint,
    export_and_benchmark_hotpath,
    format_comparison_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=250)
    parser.add_argument("--raw-weights", action="store_true", help="Evaluate raw weights instead of EMA")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--render-videos", action="store_true", help="Also render 6-skill MP4 videos & storyboard")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = BeMimicConfig.load_json(args.run_dir / "config.json")
    ckpt = args.checkpoint or (args.run_dir / "ckpt_final.pt")

    res = evaluate_checkpoint(
        cfg=cfg,
        ckpt_path=ckpt,
        device=args.device,
        use_ema=not args.raw_weights,
        num_eval_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
    )

    onnx_info = None
    if args.export_onnx:
        onnx_info = export_and_benchmark_hotpath(
            cfg=cfg,
            ckpt_path=ckpt,
            onnx_out=args.run_dir / "deploy_hotpath_fp16.onnx",
            device=args.device,
        )
        res["onnx"] = onnx_info

    # Read elapsed wall clock from metrics.jsonl if present
    wall_min = None
    mfile = args.run_dir / "metrics.jsonl"
    if mfile.exists():
        lines = [ln for ln in mfile.read_text().splitlines() if ln.strip()]
        if lines:
            last = json.loads(lines[-1])
            wall_min = float(last.get("elapsed_s", 0.0)) / 60.0

    eval_dir = args.run_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    tag = "raw" if args.raw_weights else "ema"
    json_path = eval_dir / f"eval_{ckpt.stem}_{tag}.json"
    md_path = eval_dir / f"report_{ckpt.stem}_{tag}.md"
    json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    md_text = format_comparison_markdown(
        res,
        latency_ms=onnx_info["fp16_gpu_latency_ms"] if onnx_info else None,
        wall_clock_min=wall_min,
    )
    md_path.write_text(md_text)
    print(md_text)
    print(f"Saved JSON: {json_path}\nSaved MD:   {md_path}")

    if args.render_videos:
        import subprocess, sys
        vid_out = args.run_dir / "videos" / ckpt.stem
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "render_eval_videos.py"),
            "--run-dir", str(args.run_dir),
            "--checkpoint", str(ckpt),
            "--label", f"{args.run_dir.name}-{ckpt.stem}",
            "--out-dir", str(vid_out),
            "--rollout-steps", str(args.rollout_steps),
            "--device", str(args.device),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
