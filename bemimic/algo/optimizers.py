"""Muon (Newton-Schulz spectral orthogonalization) and FlatAdam/AdamW routing."""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Adam, AdamW, Optimizer

from bemimic.config.schema import OptimConfig
from bemimic.models import BeMimicSystem, WorldModelEnsemble


def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Quintic Newton-Schulz orthogonalization (Jordan et al. / PartyMimic Muon)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1.0e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer with ``match_rms_adamw`` scaling and decoupled weight decay (wd=0.1).

    Applies spectral orthogonalization to 2D matrix weights while falling back to AdamW
    for 1D biases / LayerNorm parameters within the same module.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2.0e-4,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        ns_steps: int = 5,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1.0e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
            b1, b2 = group["adam_betas"]
            eps = group["adam_eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if not torch.isfinite(g).all():
                    continue
                state = self.state[p]

                if p.ndim == 2:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    # Nesterov lookahead before orthogonalization
                    g_nes = g.add(buf, alpha=beta)
                    orth = _zeropower_via_newtonschulz5(g_nes, steps=ns_steps)
                    # match_rms_adamw scaling: 0.2 * sqrt(max(m, n))
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
                elif p.ndim == 3:
                    # 3D batched ensemble weights [E, m, n]: orthogonalize each ensemble slice independently
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    g_nes = g.add(buf, alpha=beta)
                    scale = 0.2 * math.sqrt(max(p.shape[1], p.shape[2]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    for e in range(p.shape[0]):
                        orth_e = _zeropower_via_newtonschulz5(g_nes[e], steps=ns_steps)
                        p[e].add_(orth_e, alpha=-lr * scale)
                else:
                    # 1D biases and LayerNorm weights -> zero-wd AdamW
                    if "exp_avg" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** state["step"]
                    bc2 = 1.0 - b2 ** state["step"]
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-step_size)
        return loss


def clip_grad_double(
    params: Iterable[torch.nn.Parameter],
    max_norm: float = 1.0,
    max_elem: float = 0.1,
) -> torch.Tensor:
    """Double gradient clipping (global L2 norm + element-wise value clamp)."""
    plist = [p for p in params if p.grad is not None]
    if not plist:
        return torch.tensor(0.0)
    norm = torch.nn.utils.clip_grad_norm_(plist, max_norm)
    for p in plist:
        p.grad.clamp_(-max_elem, max_elem)
    return norm


def build_optimizers(system: BeMimicSystem, cfg: OptimConfig) -> dict[str, Optimizer]:
    """Build exact module-level optimizer routing (supports 2x independent WM ensemble for Plan A)."""
    if cfg.use_muon:
        opt_actor: Optimizer = Muon(
            system.m3_actor.parameters(),
            lr=cfg.muon_lr,
            weight_decay=cfg.muon_wd,
            momentum=cfg.muon_momentum,
            ns_steps=cfg.muon_ns_steps,
        )
    else:
        opt_actor = AdamW(system.m3_actor.parameters(), lr=cfg.flat_adam_lr, weight_decay=1.0e-4)

    wm_opts: dict[str, Optimizer] = {}
    if isinstance(system.m4_wm, WorldModelEnsemble):
        for idx, member in enumerate(system.m4_wm.members):
            if cfg.use_muon:
                wm_opts[f"wm_{idx}"] = Muon(
                    member.parameters(),
                    lr=cfg.wm_lr,
                    weight_decay=cfg.muon_wd,
                    momentum=cfg.muon_momentum,
                    ns_steps=cfg.muon_ns_steps,
                )
            else:
                wm_opts[f"wm_{idx}"] = AdamW(member.parameters(), lr=cfg.flat_adam_lr, weight_decay=1.0e-4)
    else:
        if cfg.use_muon:
            wm_opts["wm"] = Muon(
                system.m4_wm.parameters(),
                lr=cfg.wm_lr,
                weight_decay=cfg.muon_wd,
                momentum=cfg.muon_momentum,
                ns_steps=cfg.muon_ns_steps,
            )
        else:
            wm_opts["wm"] = AdamW(system.m4_wm.parameters(), lr=cfg.flat_adam_lr, weight_decay=1.0e-4)

    # M2 (low LR) + M7 readout (standard LR) isolated from M5+M6 for Plan A metric firewall
    opt_task = AdamW(
        [
            {"params": list(system.m2_task.parameters()), "lr": cfg.task_lr_start, "weight_decay": 0.0},
            {"params": list(system.m7_readout.parameters()), "lr": cfg.flat_adam_lr, "weight_decay": 0.0},
        ]
    )
    opt_bfm = Adam(
        list(system.m5_priv.parameters()) + list(system.m6_succ.parameters()),
        lr=cfg.flat_adam_lr,
        betas=(0.9, 0.99),
    )
    opt_disc = Adam(system.m8_disc.parameters(), lr=cfg.flat_adam_lr, betas=(0.5, 0.99))
    opt_critics = Adam(
        list(system.m9_q_cpr.parameters()) + list(system.m10_q_aux.parameters()),
        lr=cfg.flat_adam_lr,
        betas=(0.9, 0.99),
    )
    opt_perc = AdamW(system.m1_perc.parameters(), lr=cfg.perc_lr, weight_decay=1.0e-4)

    return {
        "actor": opt_actor,
        **wm_opts,
        "task": opt_task,
        "bfm": opt_bfm,
        "disc": opt_disc,
        "critics": opt_critics,
        "perc": opt_perc,
    }


def update_task_lr(opt_task: Optimizer, step: int, total_iters: int, lr_start: float, lr_end: float) -> float:
    """Cosine decay for M2 spherical task encoder E_phi (1e-5 -> 1e-7)."""
    frac = min(1.0, max(0.0, step / max(1, total_iters)))
    lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
    opt_task.param_groups[0]["lr"] = lr
    return lr


def _set_plateau_cosine_lr(
    opt: Optimizer,
    step: int,
    total_iters: int,
    lr_start: float,
    lr_end: float,
    hold_frac: float = 0.0,
    group_idx: int | None = None,
) -> float:
    hold_steps = int(round(max(0.0, min(0.95, hold_frac)) * total_iters))
    if step <= hold_steps:
        lr = lr_start
    else:
        frac = min(1.0, max(0.0, (step - hold_steps) / float(max(1, total_iters - hold_steps))))
        lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
    groups = [opt.param_groups[group_idx]] if group_idx is not None else opt.param_groups
    for g in groups:
        g["lr"] = lr
    return lr


def update_cosine_lrs(
    opts: dict[str, Optimizer],
    step: int,
    total_iters: int,
    cfg: OptimConfig,
    wm_only_iters: int = 0,
    m2_frozen: bool = False,
) -> dict[str, float]:
    """Plateau-then-Cosine LR schedule across all BeMimic optimizers (supports 2x WM & Stage-0 M2 boost)."""
    hold = cfg.lr_hold_frac
    muon_start = cfg.muon_lr if cfg.use_muon else cfg.flat_adam_lr
    muon_end = cfg.muon_lr_end if cfg.use_muon else cfg.flat_adam_lr_end
    wm_start = cfg.wm_lr if cfg.use_muon else cfg.flat_adam_lr
    wm_end = cfg.wm_lr_end if cfg.use_muon else cfg.flat_adam_lr_end

    lr_actor = _set_plateau_cosine_lr(opts["actor"], step, total_iters, muon_start, muon_end, hold_frac=hold)
    lr_wm = wm_start
    for k, opt in opts.items():
        if k == "wm" or k.startswith("wm_"):
            lr_wm = _set_plateau_cosine_lr(opt, step, total_iters, wm_start, wm_end, hold_frac=hold)

    # M2: frozen (0.0) when loaded from offline C1 Sobolev pretraining, else Stage-0 boost -> low-LR cosine
    if m2_frozen:
        lr_task = 0.0
        opts["task"].param_groups[0]["lr"] = 0.0
    elif wm_only_iters > 0 and step < wm_only_iters:
        lr_task = cfg.task_lr_stage0
        opts["task"].param_groups[0]["lr"] = lr_task
    else:
        lr_task = _set_plateau_cosine_lr(
            opts["task"], max(0, step - wm_only_iters), max(1, total_iters - wm_only_iters),
            cfg.task_lr_start, cfg.task_lr_end, hold_frac=0.0, group_idx=0,
        )
    if len(opts["task"].param_groups) > 1:
        _set_plateau_cosine_lr(opts["task"], step, total_iters, cfg.flat_adam_lr, cfg.flat_adam_lr_end, hold_frac=hold, group_idx=1)

    lr_flat = _set_plateau_cosine_lr(opts["bfm"], step, total_iters, cfg.flat_adam_lr, cfg.flat_adam_lr_end, hold_frac=hold)
    _set_plateau_cosine_lr(opts["disc"], step, total_iters, cfg.flat_adam_lr, cfg.flat_adam_lr_end, hold_frac=hold)
    _set_plateau_cosine_lr(opts["critics"], step, total_iters, cfg.flat_adam_lr, cfg.flat_adam_lr_end, hold_frac=hold)
    lr_perc = _set_plateau_cosine_lr(opts["perc"], step, total_iters, cfg.perc_lr, cfg.perc_lr_end, hold_frac=hold)
    return {
        "lr_muon": lr_actor,
        "lr_wm": lr_wm,
        "lr_task": lr_task,
        "lr_flat": lr_flat,
        "lr_perc": lr_perc,
    }
