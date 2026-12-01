"""100% Real-MoCap G1 Multi-Skill Dataset Builder:
  1. omniretarget/OmniRetarget_Dataset (real OMOMO robot-object, robot-terrain, robot-object-terrain)
  2. PartyMimic automatic contact-based terrain inference (terrain_infer.py) on real G1 mocap
     (Bones-SEED, MotionDecode, LAFAN1) -> up to 16 collision-checked static support boxes per clip
  3. Curated real MotionDecode 120 Hz G1 clips (Backflips/Flips, Climbing/Stairs/Wall-Climb, Ground Recovery)
  4. Existing validated G1 50 Hz base pool (LAFAN1, Bones-SEED, MotionDecode dance, seed_flips, neutral_recovery)

STRICT GUARANTEE: ZERO synthetic motions and ZERO fabricated virtual object trajectories!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from bemimic.data.converters import convert_g1_csv_to_npz, convert_omniretarget_npz
from bemimic.data.schema import ClipEntry, SkillBucket, file_sha256, save_manifest
from bemimic.data.terrain_infer import MAX_INFERRED_BOXES, infer_terrain_for_npz_file


# Curated real MotionDecode 120 Hz G1 folders (pure real robot mocap; NO fake carry boxes!)
MOTIONDECODE_CURATED_DIRS: tuple[tuple[str, SkillBucket, int], ...] = (
    # Real acrobatics & backflips
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.12.Backflip", "flip", 14),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.13.Front_Flip", "flip", 22),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.11.Side_Flip", "flip", 35),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.18.Forward_Flip_With_Backflip", "flip", 17),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.19.Koi_Flip", "flip", 20),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.17.Aerial_No_Hands", "flip", 14),
    # Real stairs, climbing, wall mounts, and parkour (terrain boxes auto-inferred via terrain_infer.py!)
    ("2.1.Basic_Environment_Interaction/2.1.1.Stairs_Up_Down/2.1.1.1.Stairs_Up", "climb", 60),
    ("2.1.Basic_Environment_Interaction/2.1.1.Stairs_Up_Down/2.1.1.2.Stairs_Down", "climb", 60),
    ("2.1.Basic_Environment_Interaction/2.1.1.Stairs_Up_Down/2.1.1.3.Stairs_Up_Down", "climb", 44),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.5.Two_Hands_Climb_Over", "climb", 80),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.14.Wall_Climb", "climb", 28),
    ("2.3.Extreme_Env_Interaction/2.3.1.Parkour/2.3.1.8.Run_Up_Wall_Mount", "climb", 50),
    ("2.2.Complex_Terrain_Interaction/2.2.1.Hurdle_Crossing", "climb", 40),
    # Real ground fall recovery & sit-to-stand (seats auto-inferred via terrain_infer.py!)
    ("1.1.Basic_Movement_Category/1.1.2.Ground_Recovery_Movement/1.1.2.4.Prone_to_Stand", "recovery", 80),
    ("1.1.Basic_Movement_Category/1.1.2.Ground_Recovery_Movement/1.1.2.6.Lie_Down_to_Stand", "recovery", 80),
    ("1.1.Basic_Movement_Category/1.1.2.Ground_Recovery_Movement/1.1.2.2.Sit_to_Stand", "recovery", 60),
    ("1.1.Basic_Movement_Category/1.1.2.Ground_Recovery_Movement/1.1.2.1.Stand_to_Sit", "recovery", 40),
    ("1.1.Basic_Movement_Category/1.1.1.High_Dynamic_Movement/1.1.1.5.Get_Up", "recovery", 32),
    ("1.1.Basic_Movement_Category/1.1.1.High_Dynamic_Movement/1.1.1.4.Stand_Up", "recovery", 32),
)


def _deterministic_split(name: str, val_ratio: float = 0.15) -> str:
    h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 1000) < int(val_ratio * 1000) else "train"


def _convert_md_worker(args: tuple[str, str, str, SkillBucket, float]) -> dict[str, Any] | None:
    csv_path_s, out_path_s, clip_name, skill, src_fps = args
    out_path = Path(out_path_s)
    try:
        if not out_path.exists():
            npz = convert_g1_csv_to_npz(csv_path_s, src_fps=src_fps, dst_fps=50, max_frames=900)
            if npz["joint_pos"].shape[0] < 25:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, **npz)
            n_frames = int(npz["joint_pos"].shape[0])
        else:
            with np.load(out_path, allow_pickle=False) as d:
                n_frames = int(d["joint_pos"].shape[0])
        return {
            "name": clip_name,
            "path": str(out_path),
            "source": "motiondecode_120hz_real",
            "split": _deterministic_split(clip_name, val_ratio=0.15),
            "skill": skill,
            "frames": n_frames,
            "has_object_ref": False,
            "has_terrain_hint": (skill == "climb"),
            "sha256": file_sha256(out_path),
        }
    except Exception:
        return None


def _convert_omniretarget_worker(args: tuple[str, str, str, str]) -> dict[str, Any] | None:
    src_npz_s, out_path_s, clip_name, subset_name = args
    out_path = Path(out_path_s)
    try:
        if not out_path.exists():
            npz = convert_omniretarget_npz(src_npz_s, dst_fps=50, max_frames=1200)
            if npz["joint_pos"].shape[0] < 25:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, **npz)
            n_frames = int(npz["joint_pos"].shape[0])
            has_obj = "object_pos_w" in npz
        else:
            with np.load(out_path, allow_pickle=False) as d:
                n_frames = int(d["joint_pos"].shape[0])
                has_obj = "object_pos_w" in d

        if subset_name == "robot-terrain":
            skill: SkillBucket = "climb"
            has_terrain = True
        elif subset_name == "robot-object-terrain":
            skill = "carry"
            has_terrain = True
        else:
            skill = "carry"
            has_terrain = False

        return {
            "name": clip_name,
            "path": str(out_path),
            "source": f"omniretarget_{subset_name}",
            "split": _deterministic_split(clip_name, val_ratio=0.15),
            "skill": skill,
            "frames": n_frames,
            "has_object_ref": has_obj,
            "has_terrain_hint": has_terrain,
            "sha256": file_sha256(out_path),
        }
    except Exception:
        return None


def _infer_terrain_worker(args: tuple[str, str]) -> tuple[str, np.ndarray, dict[str, Any]]:
    clip_name, npz_path = args
    try:
        boxes, stats = infer_terrain_for_npz_file(npz_path)
        return clip_name, boxes, stats
    except Exception:
        return clip_name, np.zeros((0, 7), dtype=np.float32), {"num_boxes": 0, "max_top_z": 0.0}


def classify_base_clip(name: str, dataset: str) -> SkillBucket:
    low = name.lower()
    if dataset == "seed_flips" or "flip" in low:
        return "flip"
    if dataset == "neutral_recovery" or any(
        k in low for k in ("fallandgetup", "getup", "get_up", "neutral_lying", "neutral_seated", "half_squat")
    ):
        return "recovery"
    if any(k in low for k in ("climb", "stair", "upstairs", "downstairs")):
        return "climb"
    return "loco_dance"


def build_g1_real_multiskill_dataset(
    output_root: str | Path,
    base_manifest_path: str | Path,
    base_windows_path: str | Path,
    motiondecode_root: str | Path,
    omniretarget_root: str | Path,
    max_loco_dance_train: int = 1200,
    max_loco_dance_val: int = 200,
    run_terrain_infer_on_base: bool = True,
    workers: int = 24,
) -> Path:
    """Build 100%-real G1 50 Hz dataset with OmniRetarget + PartyMimic terrain_infer."""
    out_root = Path(output_root)
    conv_dir = out_root / "converted_real_npz"
    conv_dir.mkdir(parents=True, exist_ok=True)

    clips: list[ClipEntry] = []

    # --- 1. Existing validated 50 Hz real G1 base library (LAFAN1, Bones-SEED, MotionDecode dance, seed_flips, neutral_recovery) ---
    base_manifest = json.loads(Path(base_manifest_path).read_text())
    windows_by_clip: dict[str, tuple[int, int]] = {}
    if Path(base_windows_path).exists():
        wdata = json.loads(Path(base_windows_path).read_text())
        for w in wdata.get("windows", []):
            if w.get("robot") == "g1":
                windows_by_clip[w["clip"]] = (int(w.get("start_frame", 0)), int(w.get("stop_frame", -1)))

    base_seed_candidates: list[ClipEntry] = []
    loco_train: list[ClipEntry] = []
    loco_val: list[ClipEntry] = []
    for row in base_manifest.get("clips", []):
        if row.get("robot") != "g1":
            continue
        p = Path(row["output"])
        if not p.exists():
            continue
        name = str(row["name"])
        ds = str(row.get("dataset", "unknown"))
        split = "val" if row.get("split") == "val" else "train"
        skill = classify_base_clip(name, ds)
        ws, we = windows_by_clip.get(name, (0, -1))
        entry = ClipEntry(
            name=name,
            path=str(p),
            source=f"base_{ds}",
            split=split,  # type: ignore[arg-type]
            skill=skill,
            frames=int(row.get("frames", 0)),
            fps=50,
            has_object_ref=False,
            has_terrain_hint=(skill == "climb"),
            window_start=ws,
            window_stop=we,
            sha256=str(row.get("output_sha256", "")),
        )
        if skill == "loco_dance":
            if ds in ("lafan1", "motiondecode"):
                clips.append(entry)
            else:
                # Prioritize real bones-seed clips with stair/box/sit/step/jump keywords for PartyMimic terrain_infer!
                low = name.lower()
                if any(k in low for k in ("sit", "chair", "box", "stair", "climb", "step", "bench", "ledge", "vault")):
                    base_seed_candidates.append(entry)
                elif split == "train":
                    loco_train.append(entry)
                else:
                    loco_val.append(entry)
        else:
            clips.append(entry)

    # Keep keyword-rich bones-seed clips (up to 600) + stratified general dance/loco clips
    base_seed_candidates.sort(key=lambda c: hashlib.md5(c.name.encode()).hexdigest())
    clips.extend(base_seed_candidates[:600])
    loco_train.sort(key=lambda c: hashlib.md5(c.name.encode()).hexdigest())
    loco_val.sort(key=lambda c: hashlib.md5(c.name.encode()).hexdigest())
    clips.extend(loco_train[:max_loco_dance_train])
    clips.extend(loco_val[:max_loco_dance_val])

    # --- 2. Real omniretarget/OmniRetarget_Dataset (G1 29-DoF: robot-object, robot-terrain, robot-object-terrain) ---
    omni_root = Path(omniretarget_root)
    omni_tasks: list[tuple[str, str, str, str]] = []
    omni_caps = {"robot-object": 600, "robot-terrain": 9999, "robot-object-terrain": 9999}
    if omni_root.exists():
        for subset in ("robot-object", "robot-terrain", "robot-object-terrain"):
            sub_dir = omni_root / subset
            if not sub_dir.exists():
                continue
            all_files = sorted(sub_dir.rglob("*.npz"))
            cap = omni_caps[subset]
            if len(all_files) > cap:
                # Deterministic uniform stride across all subjects/objects
                step = len(all_files) / float(cap)
                all_files = [all_files[int(i * step)] for i in range(cap)]
            for npz_file in all_files:
                rel_stem = str(npz_file.relative_to(sub_dir).with_suffix("")).replace("/", "__")
                cname = f"omni_{subset.replace('-', '_')}__{rel_stem}"
                out_npz = conv_dir / "omniretarget" / subset / f"{cname}.npz"
                omni_tasks.append((str(npz_file), str(out_npz), cname, subset))

    if omni_tasks:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for fut in as_completed([ex.submit(_convert_omniretarget_worker, t) for t in omni_tasks]):
                res = fut.result()
                if res is not None:
                    clips.append(ClipEntry(**res))

    # --- 3. Real MotionDecode 120 Hz G1 CSVs (flips, climbing/stairs/wall-climb, ground recovery) ---
    md_samples = Path(motiondecode_root) / "samples"
    md_tasks: list[tuple[str, str, str, SkillBucket, float]] = []
    if md_samples.exists():
        for rel_dir, skill, cap in MOTIONDECODE_CURATED_DIRS:
            d = md_samples / rel_dir
            if not d.exists():
                continue
            tag = rel_dir.split("/")[-1].replace(".", "_").replace(" ", "_")
            for csv_file in sorted(d.glob("*.csv"))[:cap]:
                cname = f"md_{skill}_{tag}_{csv_file.stem}"
                out_npz = conv_dir / "motiondecode" / skill / f"{cname}.npz"
                md_tasks.append((str(csv_file), str(out_npz), cname, skill, 120.0))

    if md_tasks:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for fut in as_completed([ex.submit(_convert_md_worker, t) for t in md_tasks]):
                res = fut.result()
                if res is not None:
                    clips.append(ClipEntry(**res))

    # --- 4. PartyMimic Automatic Contact-Based Terrain Inference (`terrain_infer.py`) ---
    # Scan all climb, recovery (sit-to-stand), omniretarget terrain/object-terrain, and bones-seed contact clips
    infer_targets: list[tuple[str, str]] = []
    clip_by_name = {c.name: c for c in clips}
    for c in clips:
        if c.skill in ("climb", "recovery") or c.has_terrain_hint or (
            run_terrain_infer_on_base and c.source in ("base_seed", "base_lafan1", "omniretarget_robot-object-terrain")
        ):
            infer_targets.append((c.name, c.path))

    inferred_boxes_map: dict[str, np.ndarray] = {}
    terrain_stats_agg = {
        "scanned_clips": len(infer_targets),
        "clips_with_inferred_boxes": 0,
        "promoted_seed_to_climb": 0,
        "total_inferred_boxes": 0,
        "foot_boxes": 0,
        "seat_boxes": 0,
        "hand_boxes": 0,
    }
    if infer_targets:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for fut in as_completed([ex.submit(_infer_terrain_worker, t) for t in infer_targets]):
                cname, boxes, st = fut.result()
                n_b = int(boxes.shape[0])
                if n_b > 0:
                    inferred_boxes_map[cname] = boxes
                    entry = clip_by_name[cname]
                    entry.num_inferred_boxes = n_b
                    entry.max_inferred_z = float(st.get("max_top_z", 0.0))
                    entry.has_terrain_hint = True
                    terrain_stats_agg["clips_with_inferred_boxes"] += 1
                    terrain_stats_agg["total_inferred_boxes"] += n_b
                    terrain_stats_agg["foot_boxes"] += int(st.get("foot_boxes", 0))
                    terrain_stats_agg["seat_boxes"] += int(st.get("seat_boxes", 0))
                    terrain_stats_agg["hand_boxes"] += int(st.get("hand_boxes", 0))
                    # Promote real bones-seed/LAFAN1 clips with significant elevated support (>= 18 cm) to climb bucket
                    if entry.skill == "loco_dance" and entry.max_inferred_z >= 0.18 and st.get("foot_boxes", 0) >= 1:
                        entry.skill = "climb"
                        terrain_stats_agg["promoted_seed_to_climb"] += 1

    # Save compact sidecar containing all PartyMimic-inferred boxes (K <= 16 per clip)
    terrain_sidecar = out_root / "inferred_terrain_boxes.npz"
    np.savez_compressed(terrain_sidecar, **inferred_boxes_map)

    summary: dict[str, dict[str, int]] = {}
    for c in clips:
        summary.setdefault(c.skill, {"train": 0, "val": 0})[c.split] += 1

    manifest_path = out_root / "manifest.json"
    save_manifest(
        manifest_path,
        clips,
        meta={
            "total_clips": len(clips),
            "zero_synthetic_data": True,
            "skill_counts": summary,
            "sources": sorted({c.source for c in clips}),
            "terrain_infer_sidecar": str(terrain_sidecar),
            "max_boxes_per_clip": MAX_INFERRED_BOXES,
            "terrain_infer_stats": terrain_stats_agg,
        },
    )
    return manifest_path
