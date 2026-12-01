#!/usr/bin/env python3
"""Prepare 100%-real BeMimic G1 50 Hz multi-skill dataset:
  - omniretarget/OmniRetarget_Dataset (real OMOMO robot-object, robot-terrain, robot-object-terrain)
  - PartyMimic automatic contact-based terrain inference (terrain_infer.py) on real G1 mocap
  - Real MotionDecode 120 Hz G1 clips (flips, climbing, recovery) + LAFAN1 + Bones-SEED
ZERO synthetic motions and ZERO fabricated object trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bemimic.data.retarget_miner import build_g1_real_multiskill_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/data/kk/BeMimic/runs/data_g1_v1"))
    parser.add_argument(
        "--base-manifest",
        type=Path,
        default=Path("/data/kk/wammimic/runs/mimic-official-recovery-training-20261122/data/manifest.json"),
    )
    parser.add_argument(
        "--base-windows",
        type=Path,
        default=Path("/data/kk/wammimic/runs/mimic-official-recovery-training-20261122/data/windows.json"),
    )
    parser.add_argument(
        "--motiondecode-root",
        type=Path,
        default=Path("/data/kk/data/MotionDecode/6380f7420c83b20b6ad50124bc6cb829a7c0b178"),
    )
    parser.add_argument(
        "--omniretarget-root",
        type=Path,
        default=Path("/data/kk/BeMimic/runs/external_datasets/OmniRetarget_Dataset"),
    )
    parser.add_argument("--max-loco-train", type=int, default=1200)
    parser.add_argument("--max-loco-val", type=int, default=200)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    manifest_path = build_g1_real_multiskill_dataset(
        output_root=args.output_root,
        base_manifest_path=args.base_manifest,
        base_windows_path=args.base_windows,
        motiondecode_root=args.motiondecode_root,
        omniretarget_root=args.omniretarget_root,
        max_loco_dance_train=args.max_loco_train,
        max_loco_dance_val=args.max_loco_val,
        workers=args.workers,
    )
    raw = json.loads(manifest_path.read_text())
    print(f"Manifest saved: {manifest_path}")
    print(json.dumps(raw["meta"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
