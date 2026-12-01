"""Canonical data schema for 100%-real BeMimic G1 50 Hz motion clips and multi-skill manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

SkillBucket = Literal["loco_dance", "flip", "climb", "carry", "recovery"]


@dataclass
class ClipEntry:
    name: str
    path: str
    source: str
    split: Literal["train", "val"]
    skill: SkillBucket
    frames: int
    fps: int = 50
    has_object_ref: bool = False
    has_terrain_hint: bool = False
    num_inferred_boxes: int = 0
    max_inferred_z: float = 0.0
    window_start: int = 0
    window_stop: int = -1
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_manifest(path: str | Path, clips: list[ClipEntry], meta: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "robot": "g1",
        "fps": 50,
        "zero_synthetic_data": True,
        "meta": meta,
        "clips": [c.to_dict() for c in clips],
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_manifest(path: str | Path) -> tuple[dict[str, Any], list[ClipEntry]]:
    raw = json.loads(Path(path).read_text())
    clips = [ClipEntry(**row) for row in raw["clips"]]
    return raw.get("meta", {}), clips
