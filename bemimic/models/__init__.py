"""Complete M1-M10 BeMimic model bundle with exact parameter accounting."""

from __future__ import annotations

import torch.nn as nn

from bemimic.config.schema import ModelConfig
from bemimic.models.actor import DualBranchActor
from bemimic.models.blocks import count_parameters
from bemimic.models.critics import CPRDiscriminator, CriticEnsemble
from bemimic.models.perception import PerceptionEncoder
from bemimic.models.privileged import PrivilegedEncoder
from bemimic.models.successor import (
    ActionConditionedHadamardQSuccessor,
    BFMSuccessorEnsemble,
    GeometryReadoutHeads,
    HadamardAlignmentSuccessor,
)
from bemimic.models.task_encoder import SphericalTaskEncoder
from bemimic.models.world_model import SemiImplicitWorldModel, WorldModelEnsemble


class BeMimicSystem(nn.Module):
    """Container holding all 10 trainable networks (M1..M10)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # Deploy hot-path (M1 + M2 + M3)
        self.m1_perc = PerceptionEncoder(cfg)
        self.m2_task = SphericalTaskEncoder(cfg)
        self.m3_actor = DualBranchActor(cfg)
        # Train-only modules (M4..M10)
        self.m4_wm: SemiImplicitWorldModel | WorldModelEnsemble = (
            WorldModelEnsemble(cfg) if cfg.wm_ensemble > 1 else SemiImplicitWorldModel(cfg)
        )
        self.m5_priv = PrivilegedEncoder(cfg)
        self.m6_succ: BFMSuccessorEnsemble | HadamardAlignmentSuccessor | ActionConditionedHadamardQSuccessor
        if cfg.use_action_hadamard_q:
            self.m6_succ = ActionConditionedHadamardQSuccessor(cfg)
        elif cfg.use_hadamard_succ:
            self.m6_succ = HadamardAlignmentSuccessor(cfg)
        else:
            self.m6_succ = BFMSuccessorEnsemble(cfg)
        self.m7_readout = GeometryReadoutHeads(cfg)
        self.m8_disc = CPRDiscriminator(cfg)
        self.m9_q_cpr = CriticEnsemble(cfg, clip_range=(-30.0, 30.0))
        self.m10_q_aux = CriticEnsemble(cfg, clip_range=(-50.0, 80.0))

    def parameter_report(self) -> dict[str, int]:
        rep = {
            "M1_perc": count_parameters(self.m1_perc),
            "M2_task": count_parameters(self.m2_task),
            "M3_actor": count_parameters(self.m3_actor),
            "M4_wm": count_parameters(self.m4_wm),
            "M5_priv": count_parameters(self.m5_priv),
            "M6_succ": count_parameters(self.m6_succ),
            "M7_readout": count_parameters(self.m7_readout),
            "M8_disc": count_parameters(self.m8_disc),
            "M9_q_cpr": count_parameters(self.m9_q_cpr),
            "M10_q_aux": count_parameters(self.m10_q_aux),
        }
        rep["deploy_total"] = rep["M1_perc"] + rep["M2_task"] + rep["M3_actor"]
        rep["train_total"] = sum(v for k, v in rep.items() if k.startswith("M"))
        return rep


__all__ = [
    "ActionConditionedHadamardQSuccessor",
    "BFMSuccessorEnsemble",
    "BeMimicSystem",
    "CPRDiscriminator",
    "CriticEnsemble",
    "DualBranchActor",
    "GeometryReadoutHeads",
    "HadamardAlignmentSuccessor",
    "PerceptionEncoder",
    "PrivilegedEncoder",
    "SemiImplicitWorldModel",
    "SphericalTaskEncoder",
    "WorldModelEnsemble",
    "count_parameters",
]
