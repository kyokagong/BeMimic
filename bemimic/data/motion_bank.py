"""GPU-resident 100%-real multi-skill motion bank for 50 Hz G1 reference trajectories,
real paired OmniRetarget 7D object poses, and PartyMimic-inferred per-clip terrain boxes (<=16).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from bemimic.data.schema import ClipEntry, SkillBucket, load_manifest
from bemimic.data.terrain_infer import MAX_INFERRED_BOXES
from bemimic.envs.g1_constants import (
    IDX_L_ANKLE,
    IDX_L_WRIST,
    IDX_PELVIS,
    IDX_R_ANKLE,
    IDX_R_WRIST,
    IDX_TORSO,
)
from bemimic.utils.math3d import (
    heading_yaw_from_quat,
    quat_apply_inv,
    quat_conj,
    quat_from_yaw,
    quat_mul,
    quat_to_rot6d,
)


class G1MotionBank:
    """Packs variable-length real 50 Hz G1 NPZ clips + real object poses + inferred terrain boxes on GPU."""

    SKILL_NAMES: tuple[SkillBucket, ...] = ("loco_dance", "flip", "climb", "carry", "recovery")

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        device: torch.device | str = "cuda",
        max_clips_per_skill: dict[str, int] | None = None,
        seed: int = 42,
    ) -> None:
        self.device = torch.device(device)
        self.split = split
        meta, all_clips = load_manifest(manifest_path)
        self.meta = meta

        # Load PartyMimic-inferred per-clip terrain boxes sidecar if present
        sidecar_path = meta.get("terrain_infer_sidecar")
        boxes_archive = (
            dict(np.load(sidecar_path, allow_pickle=False))
            if sidecar_path and Path(sidecar_path).exists()
            else {}
        )

        rng = np.random.default_rng(seed)
        by_skill: dict[str, list[ClipEntry]] = {s: [] for s in self.SKILL_NAMES}
        for c in all_clips:
            if c.split == split and c.skill in by_skill:
                by_skill[c.skill].append(c)

        selected: list[ClipEntry] = []
        for s in self.SKILL_NAMES:
            items = by_skill[s]
            cap = (max_clips_per_skill or {}).get(s)
            if cap is not None and len(items) > cap:
                idx = rng.choice(len(items), size=cap, replace=False)
                items = [items[i] for i in sorted(idx)]
            selected.extend(items)

        if not selected:
            raise RuntimeError(f"No clips loaded for split={split} from {manifest_path}")

        self.clips: list[ClipEntry] = []
        joint_pos_l: list[np.ndarray] = []
        joint_vel_l: list[np.ndarray] = []
        body_pos_l: list[np.ndarray] = []
        body_quat_l: list[np.ndarray] = []
        body_lin_l: list[np.ndarray] = []
        body_ang_l: list[np.ndarray] = []
        obj_pos_l: list[np.ndarray] = []
        obj_quat_l: list[np.ndarray] = []
        obj_vel_l: list[np.ndarray] = []
        obj_con_l: list[np.ndarray] = []
        has_obj_l: list[bool] = []
        offsets: list[int] = []
        lengths: list[int] = []
        win_starts: list[int] = []
        win_stops: list[int] = []
        skill_ids: list[int] = []
        clip_boxes_l: list[np.ndarray] = []
        clip_num_boxes_l: list[int] = []

        cursor = 0
        for entry in selected:
            p = Path(entry.path)
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as d:
                jp = d["joint_pos"].astype(np.float32)
                jv = d["joint_vel"].astype(np.float32)
                bp = d["body_pos_w"].astype(np.float32)
                bq = d["body_quat_w"].astype(np.float32)
                bl = d["body_lin_vel_w"].astype(np.float32)
                ba = d["body_ang_vel_w"].astype(np.float32)
                T = jp.shape[0]
                if T < 4:
                    continue
                if "object_pos_w" in d and "object_contact" in d:
                    op = d["object_pos_w"].astype(np.float32)
                    oq = (
                        d["object_quat_w"].astype(np.float32)
                        if "object_quat_w" in d
                        else np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 1))
                    )
                    ov = (
                        d["object_lin_vel_w"].astype(np.float32)
                        if "object_lin_vel_w" in d
                        else np.zeros((T, 3), dtype=np.float32)
                    )
                    oc = d["object_contact"].astype(np.float32)
                    ho = True
                else:
                    op = np.zeros((T, 3), dtype=np.float32)
                    oq = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 1))
                    ov = np.zeros((T, 3), dtype=np.float32)
                    oc = np.zeros((T, 2), dtype=np.float32)
                    ho = False

            # Pack up to 16 PartyMimic-inferred static boxes for this clip
            padded_b = np.zeros((MAX_INFERRED_BOXES, 7), dtype=np.float32)
            raw_b = boxes_archive.get(entry.name)
            nb = 0
            if raw_b is not None and raw_b.shape[0] > 0:
                nb = min(MAX_INFERRED_BOXES, int(raw_b.shape[0]))
                padded_b[:nb] = raw_b[:nb].astype(np.float32)

            self.clips.append(entry)
            joint_pos_l.append(jp)
            joint_vel_l.append(jv)
            body_pos_l.append(bp)
            body_quat_l.append(bq)
            body_lin_l.append(bl)
            body_ang_l.append(ba)
            obj_pos_l.append(op)
            obj_quat_l.append(oq)
            obj_vel_l.append(ov)
            obj_con_l.append(oc)
            has_obj_l.append(ho)
            offsets.append(cursor)
            lengths.append(T)
            ws = max(0, min(entry.window_start, T - 2))
            we = T - 1 if entry.window_stop <= 0 else max(ws + 1, min(entry.window_stop, T - 1))
            win_starts.append(ws)
            win_stops.append(we)
            skill_ids.append(self.SKILL_NAMES.index(entry.skill))
            clip_boxes_l.append(padded_b)
            clip_num_boxes_l.append(nb)
            cursor += T

        self.num_clips = len(self.clips)
        self.total_frames = cursor

        self.joint_pos = torch.from_numpy(np.concatenate(joint_pos_l, axis=0)).to(self.device)
        self.joint_vel = torch.from_numpy(np.concatenate(joint_vel_l, axis=0)).to(self.device)
        self.body_pos_w = torch.from_numpy(np.concatenate(body_pos_l, axis=0)).to(self.device)
        self.body_quat_w = torch.from_numpy(np.concatenate(body_quat_l, axis=0)).to(self.device)
        self.body_lin_vel_w = torch.from_numpy(np.concatenate(body_lin_l, axis=0)).to(self.device)
        self.body_ang_vel_w = torch.from_numpy(np.concatenate(body_ang_l, axis=0)).to(self.device)
        self.object_pos_w = torch.from_numpy(np.concatenate(obj_pos_l, axis=0)).to(self.device)
        self.object_quat_w = torch.from_numpy(np.concatenate(obj_quat_l, axis=0)).to(self.device)
        self.object_lin_vel_w = torch.from_numpy(np.concatenate(obj_vel_l, axis=0)).to(self.device)
        self.object_contact = torch.from_numpy(np.concatenate(obj_con_l, axis=0)).to(self.device)

        self.clip_offsets = torch.tensor(offsets, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.clip_win_starts = torch.tensor(win_starts, dtype=torch.long, device=self.device)
        self.clip_win_stops = torch.tensor(win_stops, dtype=torch.long, device=self.device)
        self.clip_skill_ids = torch.tensor(skill_ids, dtype=torch.long, device=self.device)
        self.clip_has_obj = torch.tensor(has_obj_l, dtype=torch.bool, device=self.device)
        self.clip_terrain_boxes = torch.from_numpy(np.stack(clip_boxes_l, axis=0)).to(self.device)  # [C, 16, 7]
        self.clip_num_boxes = torch.tensor(clip_num_boxes_l, dtype=torch.long, device=self.device)  # [C]

        self.skill_clip_indices: dict[str, torch.Tensor] = {}
        for i, s in enumerate(self.SKILL_NAMES):
            idx = torch.nonzero(self.clip_skill_ids == i, as_tuple=False).squeeze(-1)
            self.skill_clip_indices[s] = idx

    def sample_clips_and_frames(
        self,
        n: int,
        skill_weights: dict[str, float] | None = None,
        start_at_zero: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``n`` (clip_idx, local_frame_idx) pairs balanced across skill buckets."""
        weights = skill_weights or {s: 1.0 for s in self.SKILL_NAMES}
        avail = [(s, float(weights.get(s, 0.0))) for s in self.SKILL_NAMES if len(self.skill_clip_indices[s]) > 0]
        probs = torch.tensor([w for _, w in avail], device=self.device, dtype=torch.float32)
        if probs.sum() <= 0:
            probs = torch.ones_like(probs)
        probs = probs / probs.sum()
        chosen_bucket = torch.multinomial(probs, num_samples=n, replacement=True)

        clip_ids = torch.empty(n, dtype=torch.long, device=self.device)
        for bi, (s, _) in enumerate(avail):
            mask = chosen_bucket == bi
            cnt = int(mask.sum().item())
            if cnt == 0:
                continue
            pool = self.skill_clip_indices[s]
            ridx = torch.randint(0, len(pool), (cnt,), device=self.device)
            clip_ids[mask] = pool[ridx]

        if start_at_zero:
            frames = self.clip_win_starts[clip_ids].clone()
        else:
            starts = self.clip_win_starts[clip_ids]
            stops = self.clip_win_stops[clip_ids].clamp_min(starts + 1)
            u = torch.rand(n, device=self.device)
            frames = starts + (u * (stops - starts).float()).long()
        return clip_ids, frames

    def get_global_indices(self, clip_ids: torch.Tensor, local_frames: torch.Tensor) -> torch.Tensor:
        max_f = (self.clip_lengths[clip_ids] - 1).clamp_min(0)
        clamped = local_frames.clamp(min=0)
        clamped = torch.minimum(clamped, max_f)
        return self.clip_offsets[clip_ids] + clamped

    def build_task_ref_187(
        self,
        clip_ids: torch.Tensor,
        local_frames: torch.Tensor,
        include_global_root: bool = False,
    ) -> torch.Tensor:
        """Construct terrain-free 187D reference task state ``x_ref = [body_160, s_inter_27]``."""
        gidx = self.get_global_indices(clip_ids, local_frames)
        bp = self.body_pos_w[gidx]
        bq = self.body_quat_w[gidx]
        bl = self.body_lin_vel_w[gidx]
        ba = self.body_ang_vel_w[gidx]
        jp = self.joint_pos[gidx]
        jv = self.joint_vel[gidx]

        root_pos = bp[:, IDX_PELVIS]
        root_quat = bq[:, IDX_PELVIS]
        yaw = heading_yaw_from_quat(root_quat)
        q_yaw = quat_from_yaw(yaw)

        q_local_root = quat_mul(quat_conj(q_yaw), root_quat)
        root_rot6d = quat_to_rot6d(q_local_root)
        root_lin_loc = quat_apply_inv(q_yaw, bl[:, IDX_PELVIS])
        root_ang_loc = quat_apply_inv(q_yaw, ba[:, IDX_PELVIS])

        rel_bp = bp - root_pos[:, None, :]
        rel_bp_loc = quat_apply_inv(q_yaw[:, None, :].expand(-1, 14, -1), rel_bp).reshape(-1, 42)

        key_ids = (IDX_PELVIS, IDX_TORSO, IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE)
        key_q = bq[:, key_ids]
        key_q_loc = quat_mul(quat_conj(q_yaw[:, None, :].expand(-1, 6, -1)), key_q)
        key_rot6d = quat_to_rot6d(key_q_loc).reshape(-1, 36)

        rho = torch.stack([root_pos[:, 0], root_pos[:, 1], torch.cos(yaw), torch.sin(yaw)], dim=-1)
        if not include_global_root:
            rho = torch.zeros_like(rho)

        ee_z = bp[:, (IDX_L_WRIST, IDX_R_WRIST, IDX_L_ANKLE, IDX_R_ANKLE), 2]
        has_obj = self.clip_has_obj[clip_ids].float()
        is_rec = (self.clip_skill_ids[clip_ids] == self.SKILL_NAMES.index("recovery")).float()
        mode_bits = torch.stack(
            [torch.full_like(has_obj, 1.0 if include_global_root else 0.0), has_obj, is_rec], dim=-1
        )

        body_160 = torch.cat(
            [
                root_pos[:, 2:3], root_rot6d, root_lin_loc, root_ang_loc,
                jp, jv, rel_bp_loc, key_rot6d, rho, ee_z, mode_bits,
            ],
            dim=-1,
        )

        # Real paired 27D s^inter (strictly zero-padded whenever has_obj == 0!)
        obj_pos = self.object_pos_w[gidx]
        obj_quat = self.object_quat_w[gidx]
        obj_lin = self.object_lin_vel_w[gidx]
        obj_con = self.object_contact[gidx]

        obj_rel = quat_apply_inv(q_yaw, obj_pos - root_pos)
        obj_rot6d = quat_to_rot6d(quat_mul(quat_conj(q_yaw), obj_quat))
        obj_lin_loc = quat_apply_inv(q_yaw, obj_lin)
        obj_ang_loc = torch.zeros_like(obj_lin_loc)
        last_gidx = self.clip_offsets[clip_ids] + (self.clip_lengths[clip_ids] - 1)
        goal_disp = quat_apply_inv(q_yaw, self.object_pos_w[last_gidx] - obj_pos)
        s_obj = torch.cat([obj_rel, obj_rot6d, obj_lin_loc, obj_ang_loc, goal_disp, has_obj[:, None]], dim=-1)

        lw_to_obj = quat_apply_inv(q_yaw, obj_pos - bp[:, IDX_L_WRIST])
        rw_to_obj = quat_apply_inv(q_yaw, obj_pos - bp[:, IDX_R_WRIST])
        s_con = torch.cat([obj_con, lw_to_obj, rw_to_obj], dim=-1)
        s_inter = torch.cat([s_obj, s_con], dim=-1) * has_obj[:, None]
        return torch.cat([body_160, s_inter], dim=-1)

    def sample_cpr_expert_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample positive real expert states (getup/carry/climb/dance) for M8 CPR discriminator."""
        cpr_weights = {
            "loco_dance": 0.30,
            "flip": 0.10,
            "climb": 0.15,
            "carry": 0.15,
            "recovery": 0.30,
        }
        clip_ids, frames = self.sample_clips_and_frames(batch_size, skill_weights=cpr_weights)
        x_task_187 = self.build_task_ref_187(clip_ids, frames)
        x_body_155 = torch.cat([x_task_187[:, :149], x_task_187[:, 153:157], x_task_187[:, 158:160]], dim=-1)
        s_inter_27 = x_task_187[:, 160:187]
        return {
            "x_body_155": x_body_155,
            "s_inter_27": s_inter_27,
            "x_task_187": x_task_187,
        }
