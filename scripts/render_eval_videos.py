#!/usr/bin/env python3
"""Render real MuJoCo EGL evaluation videos (MP4 + 3x2 grid + storyboard PNG) for all 5 skills + 2000N knockdown."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from bemimic.algo.ema import ThreeWayEMA
from bemimic.config.schema import BeMimicConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.envs.g1_constants import IDX_PELVIS
from bemimic.envs.g1_warp_env import G1WarpEnv
from bemimic.models import BeMimicSystem


def _load_system(cfg: BeMimicConfig, ckpt_path: Path | None, device: str, use_ema: bool = True) -> BeMimicSystem | None:
    if ckpt_path is None:
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sys = BeMimicSystem(cfg.model).to(device).eval()
    sys.load_state_dict(ckpt["system"])
    if use_ema and "ema" in ckpt:
        ema = ThreeWayEMA(sys, cfg.optim).to(device).eval()
        ema.load_state_dict(ckpt["ema"])
        sys.m3_actor.load_state_dict(ema.m3_actor_ema.state_dict())
        sys.m1_perc.load_state_dict(ema.m1_perc_ema.state_dict())
        sys.m6_succ.load_state_dict(ema.m6_succ_ema.state_dict())
        sys.m9_q_cpr.load_state_dict(ema.m9_q_cpr_ema.state_dict())
        sys.m10_q_aux.load_state_dict(ema.m10_q_aux_ema.state_dict())
    return sys


def _annotate_frame(rgb: np.ndarray, title: str, stats: str, alert: str = "") -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    # Semi-opaque dark top HUD bar
    draw.rectangle([(0, 0), (w, 46)], fill=(18, 22, 30))
    draw.text((10, 6), title, fill=(240, 245, 255))
    draw.text((10, 25), stats, fill=(140, 225, 195))
    if alert:
        draw.rectangle([(w - 220, 4), (w - 6, 42)], fill=(195, 40, 40))
        draw.text((w - 210, 15), alert, fill=(255, 255, 255))
    return np.asarray(img)


def _write_mp4_ffmpeg(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "fast", "-crf", "22", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


@torch.no_grad()
def record_scenario(
    env: G1WarpEnv,
    sys: BeMimicSystem | None,
    renderer: mujoco.Renderer,
    mj_data: mujoco.MjData,
    scenario: str,
    skill: str,
    rollout_steps: int,
    label: str,
    forced_lying: bool = False,
    knockdown_step: int | None = None,
    use_deploy_hotpath: bool = True,
) -> tuple[list[np.ndarray], dict]:
    device = env.device
    N = env.num_envs
    cids, fids = env.bank.sample_clips_and_frames(N, skill_weights={skill: 1.0}, start_at_zero=True)
    # Pick a clean representative clip for env 0 (prefer clips with inferred boxes for climb, object for carry)
    if skill == "climb":
        has_box = env.bank.clip_num_boxes[cids] > 0
        if has_box.any():
            idx0 = int(torch.nonzero(has_box, as_tuple=False)[0].item())
            cids[0] = cids[idx0]
            fids[0] = fids[idx0]
    elif skill == "carry":
        has_obj = env.bank.clip_has_obj[cids]
        if has_obj.any():
            idx0 = int(torch.nonzero(has_obj, as_tuple=False)[0].item())
            cids[0] = cids[idx0]
            fids[0] = fids[idx0]

    lie_mask = torch.full((N,), forced_lying, dtype=torch.bool, device=device)
    obs = env.reset(forced_clips=cids, forced_frames=fids, forced_lying=lie_mask)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.8
    cam.elevation = -16.0
    cam.azimuth = 135.0

    frames: list[np.ndarray] = []
    r_hist, tilt_hist, pz_hist, up_hist = [], [], [], []
    smooth_lookat: np.ndarray | None = None

    for t in range(rollout_steps):
        if knockdown_step is not None and t == knockdown_step:
            env.trigger_knockdown(torch.arange(N, device=device, dtype=torch.long))

        if sys is None:
            action = obs["q_ref_skip"]
        else:
            tau_1d = torch.where(
                obs["e_tilt"] > 0.70,
                torch.ones_like(obs["e_tilt"]),
                torch.zeros_like(obs["e_tilt"]),
            )
            tau_cmd = tau_1d.unsqueeze(-1)
            if use_deploy_hotpath:
                h_env, v_hat, z_tilde = sys.m1_perc(obs["depth_8f"], obs["lidar"], obs["o_t"], obs["s_inter"], 0.0)
                z_loc_raw = sys.m2_task(obs["x_ref_loc"])
                z_gol = sys.m2_task(obs["x_ref_goal"])
                z_loc = torch.where((tau_1d >= 0.5).unsqueeze(-1), z_gol, z_loc_raw)
                m_loc, m_gol = sys.m2_task.compute_logo_pair(z_tilde, z_loc, z_gol, use_logo=sys.cfg.use_logo)
                action = sys.m3_actor(
                    obs["o_hist"], h_env, v_hat, obs["s_inter"], obs["o_t"],
                    m_loc, m_gol, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"],
                    tau_cmd=tau_cmd,
                )
            else:
                h_priv = sys.m5_priv(obs["m_t"], obs["v_sim"], obs["xi"])
                z_cur = sys.m2_task(obs["x_task"])
                z_loc_raw = sys.m2_task(obs["x_ref_loc"])
                z_gol = sys.m2_task(obs["x_ref_goal"])
                z_loc = torch.where((tau_1d >= 0.5).unsqueeze(-1), z_gol, z_loc_raw)
                m_loc, m_gol = sys.m2_task.compute_logo_pair(z_cur, z_loc, z_gol, use_logo=sys.cfg.use_logo)
                action = sys.m3_actor(
                    obs["o_hist"], h_priv, obs["v_sim"], obs["s_inter"], obs["o_t"],
                    m_loc, m_gol, obs["e_err"], obs["e_tilt"], obs["q_ref_skip"],
                    tau_cmd=tau_cmd,
                )

        obs, r_mb, _, info = env.step(action)
        r0 = float(r_mb[0].item())
        tilt0 = float(obs["e_tilt"][0].item())
        pz0 = float(obs["body_pos_w"][0, IDX_PELVIS, 2].item())
        up0 = 1.0 if tilt0 < 0.7 else 0.0
        r_hist.append(r0)
        tilt_hist.append(tilt0)
        pz_hist.append(pz0)
        up_hist.append(up0)

        # Render every 2nd step (25 fps == real-time 50 Hz / 2)
        if t % 2 == 0:
            mj_data.qpos[:] = env.qpos[0].detach().cpu().numpy()
            mj_data.qvel[:] = env.qvel[0].detach().cpu().numpy()
            if env.d_wp.mocap_pos is not None and env.mj_model.nmocap > 0:
                mj_data.mocap_pos[:] = env.mocap_pos[0].detach().cpu().numpy()
            mujoco.mj_forward(env.mj_model, mj_data)

            pelvis_w = mj_data.xpos[env.pelvis_bid].copy()
            target_look = np.array([pelvis_w[0], pelvis_w[1], max(0.55, float(pelvis_w[2]))], dtype=np.float64)
            if smooth_lookat is None:
                smooth_lookat = target_look
            else:
                smooth_lookat = 0.85 * smooth_lookat + 0.15 * target_look
            cam.lookat[:] = smooth_lookat

            scene_opt = mujoco.MjvOption()
            scene_opt.geomgroup[:] = 1  # Show ALL groups including 3D terrain & group=5 PartyMimic boxes!
            renderer.update_scene(mj_data, camera=cam, scene_option=scene_opt)
            rgb = renderer.render()
            alert = ""
            if knockdown_step is not None and knockdown_step <= t < knockdown_step + 10:
                alert = "2000N KNOCKDOWN!"
            elif tilt0 >= 0.7:
                alert = f"FALLEN (tilt {np.degrees(tilt0):.0f} deg)"
            title = f"{label} | {scenario} ({skill})"
            stats = (
                f"t={t/50.0:4.2f}s | r_MB={r0:.3f} | tilt={np.degrees(tilt0):4.1f} deg | "
                f"pelvis_z={pz0:.2f}m | up={'YES' if up0 > 0.5 else 'NO '}"
            )
            frames.append(_annotate_frame(rgb, title, stats, alert))

    summary = {
        "scenario": scenario,
        "skill": skill,
        "mean_r_mb": float(np.mean(r_hist)),
        "mean_upright": float(np.mean(up_hist)),
        "mean_tilt_deg": float(np.degrees(np.mean(tilt_hist))),
        "min_pelvis_z": float(np.min(pz_hist)),
        "end_pelvis_z": float(pz_hist[-1]),
        "first_fall_s": next((i / 50.0 for i, u in enumerate(up_hist) if u < 0.5), float(rollout_steps / 50.0)),
    }
    return frames, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="None = pure q_ref_skip baseline")
    parser.add_argument("--label", type=str, default="BeMimic")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rollout-steps", type=int, default=200)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    cfg = BeMimicConfig.load_json(args.run_dir / "config.json")
    cfg.env.num_envs = 8
    cfg.env.enable_realtime_depth = True
    bank = G1MotionBank(f"{cfg.data.dataset_root}/manifest.json", split="val", device=args.device)
    env = G1WarpEnv(cfg, bank, device=args.device, eval_mode=True)
    sys = _load_system(cfg, args.checkpoint, args.device, use_ema=True)

    mj_data = mujoco.MjData(env.mj_model)
    # Brighten headlight & add gentle sky/ambient so terrain, boxes, and robot are crisp
    env.mj_model.vis.headlight.ambient[:] = [0.45, 0.48, 0.52]
    env.mj_model.vis.headlight.diffuse[:] = [0.75, 0.75, 0.75]
    env.mj_model.vis.headlight.specular[:] = [0.25, 0.25, 0.25]
    renderer = mujoco.Renderer(env.mj_model, height=args.height, width=args.width)

    scenarios = [
        ("01_loco_dance", "loco_dance", False, None),
        ("02_flip", "flip", False, None),
        ("03_climb", "climb", False, None),
        ("04_carry", "carry", False, None),
        ("05_recovery_lying", "recovery", True, None),
        ("06_knockdown_2000N", "loco_dance", False, 50),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_frames: dict[str, list[np.ndarray]] = {}
    summaries: list[dict] = []

    for sc_name, skill, lie, kd in scenarios:
        frames, summ = record_scenario(
            env, sys, renderer, mj_data, sc_name, skill, args.rollout_steps, args.label,
            forced_lying=lie, knockdown_step=kd, use_deploy_hotpath=True,
        )
        all_frames[sc_name] = frames
        summaries.append(summ)
        mp4_path = args.out_dir / f"{sc_name}.mp4"
        _write_mp4_ffmpeg(frames, mp4_path, fps=25)
        print(f"Rendered {mp4_path} | r_MB={summ['mean_r_mb']:.3f} up={summ['mean_upright']*100:.1f}% fall_t={summ['first_fall_s']:.2f}s", flush=True)

    # Compose 3x2 grid MP4
    n_f = min(len(v) for v in all_frames.values())
    order = [s[0] for s in scenarios]
    grid_frames = []
    for i in range(n_f):
        row1 = np.concatenate([all_frames[order[0]][i], all_frames[order[1]][i], all_frames[order[2]][i]], axis=1)
        row2 = np.concatenate([all_frames[order[3]][i], all_frames[order[4]][i], all_frames[order[5]][i]], axis=1)
        grid_frames.append(np.concatenate([row1, row2], axis=0))
    grid_mp4 = args.out_dir / "all_skills_grid.mp4"
    _write_mp4_ffmpeg(grid_frames, grid_mp4, fps=25)
    print(f"Rendered grid video: {grid_mp4}", flush=True)

    # Save 4-timestamp storyboard PNG (t = 0.2s, 0.8s, 1.6s, 3.2s) for instant visual inspection
    sample_ts = [5, 20, 40, min(80, n_f - 1)]
    rows = []
    for sc in order:
        strip = np.concatenate([all_frames[sc][idx] for idx in sample_ts], axis=1)
        rows.append(strip)
    storyboard = np.concatenate(rows, axis=0)
    sb_path = args.out_dir / "storyboard_6skills.png"
    Image.fromarray(storyboard).save(sb_path)
    print(f"Saved storyboard PNG: {sb_path}", flush=True)

    (args.out_dir / "video_summary.json").write_text(json.dumps(summaries, indent=2))
    renderer.close()


if __name__ == "__main__":
    main()
