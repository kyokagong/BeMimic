"""Three-way differentiated EMA manager (Actor Polyak / Target EMA / No slow EMA for M4 WM)."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from bemimic.config.schema import OptimConfig
from bemimic.models import BeMimicSystem


@torch.no_grad()
def polyak_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    one_minus = 1.0 - decay
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.mul_(decay).add_(sp, alpha=one_minus)
    for tb, sb in zip(target.buffers(), source.buffers()):
        tb.copy_(sb)


class ThreeWayEMA(nn.Module):
    """Maintains shadow EMA weights with strict separation per docs/design/index.html Section 5:

    1. Actor Polyak EMA (M3, decay=0.995): absorbs Muon orthogonal step variance; used for eval/ONNX/collection.
    2. Target EMA (M6 S_xi, M9 Q_CPR, M10 Q_AUX, decay=0.995): stabilizes action-free TD bootstrapping.
    3. Perception light EMA (M1, decay=0.99): smooths real-time depth+LiDAR features.
    * M4 World Model deliberately has NO slow EMA (uses latest weights + wm_guard=5).
    """

    def __init__(self, system: BeMimicSystem, cfg: OptimConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.m3_actor_ema = copy.deepcopy(system.m3_actor).eval()
        self.m6_succ_ema = copy.deepcopy(system.m6_succ).eval()
        self.m9_q_cpr_ema = copy.deepcopy(system.m9_q_cpr).eval()
        self.m10_q_aux_ema = copy.deepcopy(system.m10_q_aux).eval()
        self.m1_perc_ema = copy.deepcopy(system.m1_perc).eval()

        for p in self.parameters():
            p.requires_grad_(False)

    def update_actor(self, system: BeMimicSystem) -> None:
        polyak_update(self.m3_actor_ema, system.m3_actor, self.cfg.actor_ema_decay)

    def update_bfm_target(self, system: BeMimicSystem, step: int | None = None) -> None:
        decay = (
            self.cfg.target_ema_decay_early
            if (step is not None and step < self.cfg.target_ema_switch_iter)
            else self.cfg.target_ema_decay
        )
        polyak_update(self.m6_succ_ema, system.m6_succ, decay)

    def update_critics_target(self, system: BeMimicSystem) -> None:
        polyak_update(self.m9_q_cpr_ema, system.m9_q_cpr, self.cfg.target_ema_decay)
        polyak_update(self.m10_q_aux_ema, system.m10_q_aux, self.cfg.target_ema_decay)

    def update_perc(self, system: BeMimicSystem) -> None:
        polyak_update(self.m1_perc_ema, system.m1_perc, self.cfg.perc_ema_decay)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
