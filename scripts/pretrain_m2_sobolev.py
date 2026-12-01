#!/usr/bin/env python3
"""Phase-0 Offline C^1 Sobolev Metric Pretraining & 5-Manifold Gate Audit for BeMimic M2 (E_phi).

Trains M2 (SphericalTaskEncoder, 187D -> 256D on sqrt(256)*S^255) offline on 100% real G1 mocap
frames from runs/data_g1_v1/manifest.json plus physically structured tracking/squat/lying
perturbations so the exact Mercer PSD reward r*(z_a, z_b) = <z_a, z_b>/d matches K_phys(x_a, x_b)
in BOTH C^0 value AND C^1 Jacobian before RL Step 1 begins.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from bemimic.algo.plan_a import SobolevMetricEncoderLoss, compute_physical_kernel_187, spherical_reward
from bemimic.config.schema import ModelConfig
from bemimic.data.motion_bank import G1MotionBank
from bemimic.models.task_encoder import SphericalTaskEncoder
from bemimic.utils.math3d import quat_to_rot6d


SKILL_WEIGHTS = {"loco_dance": 0.30, "flip": 0.15, "climb": 0.20, "carry": 0.15, "recovery": 0.20}


def _make_pitch_roll_rot6d(pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    q = torch.stack([cp * cr, cp * sr, sp * cr, -sp * sr], dim=-1)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    return quat_to_rot6d(q)


@torch.no_grad()
def _build_cached_pool(bank: G1MotionBank, n_total: int, chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-compute (x0, x_near, x_far) 187D GPU pool from real mocap frames for 8x faster Sobolev training."""
    x0_l, xn_l, xf_l = [], [], []
    rem = n_total
    while rem > 0:
        cur = min(rem, chunk)
        cids, fids = bank.sample_clips_and_frames(cur, skill_weights=SKILL_WEIGHTS, start_at_zero=False)
        dt_n = torch.randint(1, 9, (cur,), device=bank.device)
        dt_f = torch.randint(12, 61, (cur,), device=bank.device)
        x0_l.append(bank.build_task_ref_187(cids, fids))
        xn_l.append(bank.build_task_ref_187(cids, fids + dt_n))
        xf_l.append(bank.build_task_ref_187(cids, fids + dt_f))
        rem -= cur
    return torch.cat(x0_l, dim=0), torch.cat(xn_l, dim=0), torch.cat(xf_l, dim=0)


@torch.no_grad()
def _perturb_tracking(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    y = x.clone()
    n = y.shape[0]
    dev = y.device
    s = scale * torch.empty((n, 1), device=dev).uniform_(0.10, 1.25)
    y[:, 0:1] = (y[:, 0:1] + torch.randn((n, 1), device=dev) * 0.05 * s).clamp(0.10, 1.80)
    y[:, 1:7] = y[:, 1:7] + torch.randn((n, 6), device=dev) * 0.08 * s
    y[:, 7:13] = y[:, 7:13] + torch.randn((n, 6), device=dev) * 0.25 * s
    y[:, 13:42] = y[:, 13:42] + torch.randn((n, 29), device=dev) * 0.18 * s
    y[:, 42:71] = y[:, 42:71] + torch.randn((n, 29), device=dev) * 0.80 * s
    y[:, 71:113] = y[:, 71:113] + torch.randn((n, 42), device=dev) * 0.05 * s
    y[:, 113:149] = y[:, 113:149] + torch.randn((n, 36), device=dev) * 0.08 * s
    has_obj = y[:, 178:179] > 0.5
    if has_obj.any():
        obj_n = torch.randn((n, 3), device=dev) * 0.06 * s
        y[:, 160:163] = torch.where(has_obj, y[:, 160:163] + obj_n, y[:, 160:163])
        y[:, 175:178] = torch.where(has_obj, y[:, 175:178] + obj_n, y[:, 175:178])
    return y


@torch.no_grad()
def _perturb_squat(x_stand: torch.Tensor) -> torch.Tensor:
    y = x_stand.clone()
    n = y.shape[0]
    dev = y.device
    drop = torch.empty((n,), device=dev).uniform_(0.18, 0.48)
    y[:, 0] = (y[:, 0] - drop).clamp(0.22, 0.62)
    pitch = torch.empty((n,), device=dev).uniform_(-0.35, 0.55)
    roll = torch.empty((n,), device=dev).uniform_(-0.25, 0.25)
    r6 = _make_pitch_roll_rot6d(pitch, roll)
    y[:, 1:7] = r6
    y[:, 113:119] = r6
    y[:, 119:125] = r6 + torch.randn((n, 6), device=dev) * 0.06
    y[:, 13:42] = y[:, 13:42] + torch.randn((n, 29), device=dev) * 0.45
    y[:, 42:71] = y[:, 42:71] * torch.empty((n, 1), device=dev).uniform_(0.0, 0.3) + torch.randn((n, 29), device=dev) * 0.2
    y[:, 71:113] = y[:, 71:113] + torch.randn((n, 42), device=dev) * 0.12
    return y


@torch.no_grad()
def _perturb_lying(x_stand: torch.Tensor) -> torch.Tensor:
    y = x_stand.clone()
    n = y.shape[0]
    dev = y.device
    y[:, 0] = torch.empty((n,), device=dev).uniform_(0.14, 0.42)
    sign = torch.where(torch.rand((n,), device=dev) < 0.5, torch.ones(n, device=dev), -torch.ones(n, device=dev))
    pitch = sign * torch.empty((n,), device=dev).uniform_(0.95, 1.75)
    roll = torch.empty((n,), device=dev).uniform_(-0.75, 0.75)
    r6 = _make_pitch_roll_rot6d(pitch, roll)
    y[:, 1:7] = r6
    y[:, 113:119] = r6
    y[:, 119:125] = r6 + torch.randn((n, 6), device=dev) * 0.10
    y[:, 7:13] = torch.randn((n, 6), device=dev) * 0.25
    y[:, 13:42] = y[:, 13:42] + torch.randn((n, 29), device=dev) * 0.55
    y[:, 42:71] = torch.randn((n, 29), device=dev) * 0.40
    y[:, 71:113] = y[:, 71:113] + torch.randn((n, 42), device=dev) * 0.22
    y[:, 125:149] = y[:, 125:149] + torch.randn((n, 24), device=dev) * 0.25
    return y


@torch.no_grad()
def sample_sobolev_batch_cached(
    pool_x0: torch.Tensor,
    pool_xn: torch.Tensor,
    pool_xf: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample 5-manifold pair batch from GPU cache (zero CPU/quat overhead)."""
    N = pool_x0.shape[0]
    dev = pool_x0.device
    n_near = int(round(batch_size * 0.30))
    n_far = int(round(batch_size * 0.20))
    n_cross = int(round(batch_size * 0.20))
    n_squat = int(round(batch_size * 0.15))
    n_lying = max(1, batch_size - n_near - n_far - n_cross - n_squat)

    idx_n = torch.randint(0, N, (n_near,), device=dev)
    xa_near = _perturb_tracking(pool_x0[idx_n], scale=1.0)
    xb_near = pool_xn[idx_n]

    idx_f = torch.randint(0, N, (n_far,), device=dev)
    xa_far = pool_x0[idx_f]
    xb_far = pool_xf[idx_f]

    idx_c1 = torch.randint(0, N, (n_cross,), device=dev)
    idx_c2 = torch.randint(0, N, (n_cross,), device=dev)
    xa_cross = pool_x0[idx_c1]
    xb_cross = pool_x0[idx_c2]

    idx_sq = torch.randint(0, N, (n_squat,), device=dev)
    xb_sq = pool_x0[idx_sq]
    xa_sq = _perturb_squat(xb_sq)

    idx_ly = torch.randint(0, N, (n_lying,), device=dev)
    xb_ly = pool_x0[idx_ly]
    xa_ly = _perturb_lying(xb_ly)

    x_a = torch.cat([xa_near, xa_far, xa_cross, xa_sq, xa_ly], dim=0)
    x_b = torch.cat([xb_near, xb_far, xb_cross, xb_sq, xb_ly], dim=0)
    swap = torch.rand((x_a.shape[0], 1), device=dev) < 0.5
    return torch.where(swap, x_b, x_a), torch.where(swap, x_a, x_b)


def audit_m2_manifold(
    m2_task: SphericalTaskEncoder,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
) -> dict[str, float]:
    m2_task.eval()
    x_a_req = x_a.detach().float().requires_grad_(True)
    x_b_f = x_b.detach().float()

    z_a = m2_task(x_a_req)
    z_b = m2_task(x_b_f)
    r_ab = spherical_reward(z_a, z_b)
    k_ab = compute_physical_kernel_187(x_a_req, x_b_f)

    grad_r = torch.autograd.grad(r_ab.sum(), x_a_req, create_graph=False)[0].detach()
    grad_k = torch.autograd.grad(k_ab.sum(), x_a_req, create_graph=False)[0].detach()

    with torch.no_grad():
        r_d = r_ab.detach()
        k_d = k_ab.detach()
        mae = float((r_d - k_d).abs().mean().item())
        rc = r_d - r_d.mean()
        kc = k_d - k_d.mean()
        corr = float(((rc * kc).sum() / (rc.norm() * kc.norm() + 1.0e-8)).item())

        nr = grad_r.norm(dim=-1).clamp_min(1.0e-8)
        nk = grad_k.norm(dim=-1).clamp_min(1.0e-8)
        valid_g = nk > 1.0e-5
        grad_cos = float(
            ((grad_r[valid_g] * grad_k[valid_g]).sum(dim=-1) / (nr[valid_g] * nk[valid_g])).mean().item()
        )
        grad_l2 = float((grad_r - grad_k).norm(dim=-1).mean().item())

        low_mask = (x_b_f[:, 0] - x_a_req[:, 0]) > 0.10
        dz_pos_acc = (
            float((grad_r[low_mask, 0] > 0.0).float().mean().item())
            if low_mask.any()
            else float("nan")
        )
    return {
        "k_phys_mean": round(float(k_d.mean().item()), 4),
        "r_star_mean": round(float(r_d.mean().item()), 4),
        "eps_iso_mae": round(mae, 5),
        "pearson_corr": round(corr, 4),
        "grad_cos": round(grad_cos, 4),
        "grad_l2_err": round(grad_l2, 4),
        "dz_up_sign_acc": round(dz_pos_acc, 4) if math.isfinite(dz_pos_acc) else -1.0,
    }


def run_full_val_audit(
    m2_task: SphericalTaskEncoder,
    val_x0: torch.Tensor,
    val_xn: torch.Tensor,
    val_xf: torch.Tensor,
    n_eval: int = 1024,
    seed: int = 1234,
) -> dict[str, Any]:
    gen_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(val_x0.device) if val_x0.device.type == "cuda" else None
    torch.manual_seed(seed)
    if val_x0.device.type == "cuda":
        torch.cuda.manual_seed(seed)

    N = val_x0.shape[0]
    dev = val_x0.device

    idx_n = torch.randint(0, N, (n_eval,), device=dev)
    m_near = audit_m2_manifold(m2_task, _perturb_tracking(val_x0[idx_n], scale=0.8), val_xn[idx_n])

    idx_f = torch.randint(0, N, (n_eval,), device=dev)
    m_far = audit_m2_manifold(m2_task, val_x0[idx_f], val_xf[idx_f])

    idx_c1 = torch.randint(0, N, (n_eval,), device=dev)
    idx_c2 = torch.randint(0, N, (n_eval,), device=dev)
    m_cross = audit_m2_manifold(m2_task, val_x0[idx_c1], val_x0[idx_c2])

    idx_sq = torch.randint(0, N, (n_eval,), device=dev)
    m_squat = audit_m2_manifold(m2_task, _perturb_squat(val_x0[idx_sq]), val_x0[idx_sq])

    idx_ly = torch.randint(0, N, (n_eval,), device=dev)
    m_lying = audit_m2_manifold(m2_task, _perturb_lying(val_x0[idx_ly]), val_x0[idx_ly])

    torch.random.set_rng_state(gen_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, val_x0.device)

    all_m = {
        "near_pert": m_near,
        "far_same": m_far,
        "cross_clip": m_cross,
        "squat_vs_stand": m_squat,
        "lying_vs_stand": m_lying,
    }
    mean_mae = sum(v["eps_iso_mae"] for v in all_m.values()) / float(len(all_m))
    mean_cos = sum(v["grad_cos"] for v in all_m.values()) / float(len(all_m))
    gate_pass = (
        (m_near["eps_iso_mae"] < 0.020)
        and (mean_mae < 0.025)
        and (m_near["grad_cos"] > 0.85)
        and (m_lying["grad_cos"] > 0.85)
        and (m_lying["r_star_mean"] < 0.14)
        and (m_squat["dz_up_sign_acc"] > 0.95)
    )
    return {
        "manifolds": all_m,
        "summary": {
            "mean_eps_iso_mae": round(mean_mae, 5),
            "mean_grad_cos": round(mean_cos, 4),
            "near_eps_iso_mae": m_near["eps_iso_mae"],
            "near_grad_cos": m_near["grad_cos"],
            "cross_eps_iso_mae": m_cross["eps_iso_mae"],
            "lying_r_star_mean": m_lying["r_star_mean"],
            "lying_grad_cos": m_lying["grad_cos"],
            "squat_dz_up_sign_acc": m_squat["dz_up_sign_acc"],
            "gate_pass": gate_pass,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("/data/kk/BeMimic/runs/data_g1_v1/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("/data/kk/BeMimic/runs/m2_sobolev_v10_5.pt"))
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--cache-train", type=int, default=200000)
    parser.add_argument("--cache-val", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr-end", type=float, default=1.0e-5)
    parser.add_argument("--w-metric", type=float, default=10.0)
    parser.add_argument("--w-sobolev", type=float, default=2.0)
    parser.add_argument("--w-cos", type=float, default=0.25)
    parser.add_argument("--w-uniform", type=float, default=0.0)
    parser.add_argument("--audit-every-s", type=float, default=30.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"[Sobolev M2] Loading train & val motion banks from {args.manifest} on {device}...", flush=True)
    train_bank = G1MotionBank(args.manifest, split="train", device=device, seed=args.seed)
    val_bank = G1MotionBank(args.manifest, split="val", device=device, seed=args.seed + 1)
    t_cache = time.time()
    tr_x0, tr_xn, tr_xf = _build_cached_pool(train_bank, args.cache_train)
    va_x0, va_xn, va_xf = _build_cached_pool(val_bank, args.cache_val)
    print(
        f"[Sobolev M2] Cached train={tr_x0.shape[0]} & val={va_x0.shape[0]} 187D triplets on GPU in {time.time()-t_cache:.1f}s",
        flush=True,
    )

    m_cfg = ModelConfig(profile="base")
    m2 = SphericalTaskEncoder(m_cfg).to(device)
    criterion = SobolevMetricEncoderLoss(
        w_metric=args.w_metric, w_sobolev=args.w_sobolev, w_cos=args.w_cos, w_uniform=args.w_uniform
    )
    opt = torch.optim.AdamW(m2.parameters(), lr=args.lr, weight_decay=1.0e-5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    audit_path = args.out.with_name(args.out.stem + "_audit.json")

    t0 = time.time()
    next_audit_t = args.audit_every_s
    best_score = 1.0e9
    best_audit: dict[str, Any] = {}
    step = 0

    while True:
        elapsed = time.time() - t0
        if elapsed >= args.max_seconds:
            break
        frac = min(1.0, elapsed / max(1.0, args.max_seconds))
        lr_cur = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        m2.train()
        x_a, x_b = sample_sobolev_batch_cached(tr_x0, tr_xn, tr_xf, args.batch_size)
        opt.zero_grad(set_to_none=True)
        out = criterion(m2, x_a, x_b, compute_sobolev=True)
        out["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt.step()
        step += 1

        if step % 500 == 0 or step == 1:
            print(
                f"[step {step:6d} | {elapsed:5.1f}s/{args.max_seconds:.0f}s] "
                f"lr={lr_cur:.1e} c0={float(out['loss_c0']):.5f} c1={float(out['loss_c1']):.4f} "
                f"mae={float(out['eps_iso_mae']):.5f} grad_cos={float(out['grad_cos']):.4f}",
                flush=True,
            )

        if elapsed >= next_audit_t:
            audit = run_full_val_audit(m2, va_x0, va_xn, va_xf, n_eval=1024)
            s = audit["summary"]
            score = s["mean_eps_iso_mae"] + 0.1 * (1.0 - s["mean_grad_cos"])
            print(
                f"  >>> [VAL AUDIT @ {elapsed:5.1f}s step={step}] "
                f"mean_mae={s['mean_eps_iso_mae']:.5f} near_mae={s['near_eps_iso_mae']:.5f} cross_mae={s['cross_eps_iso_mae']:.5f} "
                f"mean_cos={s['mean_grad_cos']:.4f} near_cos={s['near_grad_cos']:.4f} "
                f"lying_r*={s['lying_r_star_mean']:.4f} lying_cos={s['lying_grad_cos']:.4f} "
                f"squat_dz+={s['squat_dz_up_sign_acc']:.3f} GATE={'PASS' if s['gate_pass'] else 'WAIT'}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_audit = audit
                torch.save(
                    {
                        "m2_task": {k: v.detach().cpu() for k, v in m2.state_dict().items()},
                        "step": step,
                        "elapsed_s": round(elapsed, 2),
                        "audit": audit,
                    },
                    args.out,
                )
            next_audit_t += args.audit_every_s

    final_elapsed = time.time() - t0
    final_audit = run_full_val_audit(m2, va_x0, va_xn, va_xf, n_eval=2048)
    sf = final_audit["summary"]
    final_score = sf["mean_eps_iso_mae"] + 0.1 * (1.0 - sf["mean_grad_cos"])
    if final_score <= best_score or not args.out.exists():
        best_audit = final_audit
        torch.save(
            {
                "m2_task": {k: v.detach().cpu() for k, v in m2.state_dict().items()},
                "step": step,
                "elapsed_s": round(final_elapsed, 2),
                "audit": final_audit,
            },
            args.out,
        )

    best_audit["total_steps"] = step
    best_audit["total_elapsed_s"] = round(final_elapsed, 2)
    best_audit["checkpoint_path"] = str(args.out)
    audit_path.write_text(json.dumps(best_audit, indent=2, ensure_ascii=False))

    print("\n=== FINAL HELD-OUT SPLIT='VAL' 5-MANIFOLD AUDIT ===", flush=True)
    for k, v in best_audit["manifolds"].items():
        print(
            f"  {k:16s} | k_phys={v['k_phys_mean']:.4f} r*={v['r_star_mean']:.4f} "
            f"mae={v['eps_iso_mae']:.5f} corr={v['pearson_corr']:.4f} "
            f"grad_cos={v['grad_cos']:.4f} dz_up={v['dz_up_sign_acc']:.3f}",
            flush=True,
        )
    print(f"Summary: {json.dumps(best_audit['summary'])}", flush=True)
    print(f"Saved checkpoint: {args.out} | audit: {audit_path}", flush=True)


if __name__ == "__main__":
    main()
