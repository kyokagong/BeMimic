#!/usr/bin/env python3
"""Live bridge: continuously syncs all BeMimic runs/*/metrics.jsonl into TensorBoard event files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from torch.utils.tensorboard import SummaryWriter


TAG_GROUPS: dict[str, str] = {
    "env_r_mb": "01_env/r_mb",
    "env_r_mb_ema": "01_env/r_mb_ema",
    "env_r_aux": "01_env/r_aux",
    "env_extreme_done": "01_env/extreme_done",
    "curriculum": "01_env/curriculum",
    "wm_mse": "02_world_model/wm_mse",
    "wm_bce": "02_world_model/wm_bce",
    "wm_skipped": "02_world_model/wm_skipped",
    "loss_s": "03_bfm_repr/loss_s_td",
    "loss_d": "03_bfm_repr/loss_d_dyn",
    "loss_orth": "03_bfm_repr/loss_orth",
    "loss_wrist": "03_bfm_repr/loss_wrist",
    "lam_d": "03_bfm_repr/lam_d",
    "v_skipped": "03_bfm_repr/v_skipped",
    "J_mb": "04_actor/J_mb",
    "J_bfm": "04_actor/J_bfm",
    "v_H": "04_actor/v_H",
    "c_hat_end": "04_actor/c_hat_end",
    "loss_pi": "04_actor/loss_pi",
    "q_cpr": "04_actor/q_cpr",
    "q_aux": "04_actor/q_aux",
    "H_eff": "04_actor/H_eff",
    "a_bfm": "04_actor/a_bfm",
    "lr_muon": "04_actor/lr_muon",
    "loss_disc": "05_cpr_aux/loss_disc",
    "loss_qcpr": "05_cpr_aux/loss_qcpr",
    "loss_qaux": "05_cpr_aux/loss_qaux",
    "r_cpr_mean": "05_cpr_aux/r_cpr_mean",
    "r_aux_mean": "05_cpr_aux/r_aux_mean",
    "perc_env": "06_perception_m1/perc_env",
    "perc_vel": "06_perception_m1/perc_vel",
    "perc_obsz": "06_perception_m1/perc_obsz",
    "perc_dagger": "06_perception_m1/perc_dagger",
    "fps": "07_perf/fps",
    "upd_per_s": "07_perf/upd_per_s",
    "vram_sim_gb": "07_perf/vram_sim_gb",
    "vram_train_gb": "07_perf/vram_train_gb",
    "env_steps": "07_perf/env_steps",
    "diag/cos_g0_g1": "08_plan_c/cos_g0_g1",
    "diag/pcgrad_triggered": "08_plan_c/pcgrad_triggered",
    "diag/raw_norm_0": "08_plan_c/raw_norm_0",
    "diag/raw_norm_1": "08_plan_c/raw_norm_1",
    "diag/raw_norm_ratio": "08_plan_c/raw_norm_ratio",
    "diag/final_grad_norm": "08_plan_c/final_grad_norm",
    "diag/delta_phi_std_env1": "08_plan_c/delta_phi_std_env1",
    "diag/delta_phi_std_env2": "08_plan_c/delta_phi_std_env2",
    "env1_J_mb": "08_plan_c/env1_J_mb",
    "env2_J_mb": "08_plan_c/env2_J_mb",
    "env1_J_dphi": "08_plan_c/env1_J_dphi",
    "env2_J_dphi": "08_plan_c/env2_J_dphi",
    "plan_a/eps_iso_mae": "09_plan_a/eps_iso_mae",
    "plan_a/loss_metric": "09_plan_a/loss_metric",
    "plan_a/loss_uniform": "09_plan_a/loss_uniform",
    "plan_a/j_plan_a": "09_plan_a/j_plan_a",
    "plan_a/eff_horizon": "09_plan_a/eff_horizon",
    "plan_a/eff_horizon_env1": "09_plan_a/eff_horizon_env1",
    "plan_a/eff_horizon_env2": "09_plan_a/eff_horizon_env2",
    "plan_a/g0_gH_gap_env1": "09_plan_a/g0_gH_gap_env1",
    "plan_a/var_reduction_ratio": "09_plan_a/var_reduction_ratio",
    "plan_a/wm_disagreement": "09_plan_a/wm_disagreement",
    "plan_a/cos_g0_gH": "09_plan_a/cos_g0_gH",
    "plan_a/v_psi_mean": "09_plan_a/v_psi_mean",
    "plan_a/v_psi_std": "09_plan_a/v_psi_std",
    "plan_a/td_tgt_mean": "09_plan_a/td_tgt_mean",
    "plan_a/p_anchor_0": "09_plan_a/p_anchor_0",
    "plan_a/p_anchor_H": "09_plan_a/p_anchor_H",
    "rec_bin/b0": "10_recovery_bins/b0_lying_0_25",
    "rec_bin/b1": "10_recovery_bins/b1_sit_25_40",
    "rec_bin/b2": "10_recovery_bins/b2_squat_40_55",
    "rec_bin/b3": "10_recovery_bins/b3_half_55_68",
    "rec_bin/b4": "10_recovery_bins/b4_stand_68_up",
}


def sync_once(
    runs_dir: Path,
    tb_dir: Path,
    writers: dict[str, SummaryWriter],
    last_line: dict[str, int],
) -> int:
    added = 0
    for mfile in sorted(runs_dir.glob("*/metrics.jsonl")):
        run_name = mfile.parent.name
        if run_name.startswith("smoke"):
            continue
        lines = mfile.read_text().splitlines()
        start = last_line.get(run_name, 0)
        if len(lines) <= start:
            continue
        if run_name not in writers:
            out_dir = tb_dir / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            writers[run_name] = SummaryWriter(log_dir=str(out_dir))
        w = writers[run_name]
        for ln in lines[start:]:
            ln = ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            step = int(row.get("step", 0))
            for k, tag in TAG_GROUPS.items():
                if k in row and isinstance(row[k], (int, float)):
                    w.add_scalar(tag, float(row[k]), step)
            added += 1
        w.flush()
        last_line[run_name] = len(lines)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("/data/kk/BeMimic/runs"))
    parser.add_argument("--tb-dir", type=Path, default=Path("/data/kk/BeMimic/runs/tb_logs"))
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    args.tb_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, SummaryWriter] = {}
    last_line: dict[str, int] = {}

    while True:
        n = sync_once(args.runs_dir, args.tb_dir, writers, last_line)
        if n > 0:
            print(f"[sync_tb] synced {n} rows across {list(writers.keys())}", flush=True)
        if args.once:
            break
        time.sleep(args.interval)

    for w in writers.values():
        w.close()


if __name__ == "__main__":
    main()
