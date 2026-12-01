"""EMA-GradNorm + Multi-Group PCGrad gradient surgery (Plan C / v9, Muon-compatible)."""

from __future__ import annotations

import torch


class EMAGradNormPCGrad:
    """Aligns long-term EMA gradient norms across task/env groups and removes pairwise negative-cosine conflicts.

    Strict Muon-safe order:
      1. Compute flattened per-group gradients g_0..g_{K-1} via torch.autograd.grad.
      2. Align scales via running EMA norms (with min_norm floor so converged groups never amplify noise).
      3. Project out negative dot-product components pairwise (PCGrad).
      4. Merge into p.grad and apply double clipping (global L2 + element-wise) before a single Muon.step().
    """

    def __init__(
        self,
        num_groups: int = 2,
        ema_decay: float = 0.99,
        min_norm: float = 1.0e-3,
        group_weights: list[float] | None = None,
    ) -> None:
        self.K = num_groups
        self.decay = ema_decay
        self.min_norm = min_norm
        self.weights = group_weights if group_weights is not None else [1.0 / num_groups] * num_groups
        assert len(self.weights) == self.K
        self.ema_norms: list[float | None] = [None] * num_groups

    @staticmethod
    def _flatten_grads(grads: tuple[torch.Tensor | None, ...], params: list[torch.nn.Parameter]) -> torch.Tensor:
        flat = []
        for g, p in zip(grads, params):
            if g is None:
                flat.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1))
            else:
                flat.append(torch.nan_to_num(g.float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(-1))
        return torch.cat(flat)

    @staticmethod
    def _write_back_grads(flat_g: torch.Tensor, params: list[torch.nn.Parameter]) -> None:
        offset = 0
        for p in params:
            numel = p.numel()
            p.grad = flat_g[offset : offset + numel].view_as(p).to(p.dtype).clone()
            offset += numel

    def state_dict(self) -> dict:
        return {"ema_norms": list(self.ema_norms)}

    def load_state_dict(self, sd: dict) -> None:
        if "ema_norms" in sd and len(sd["ema_norms"]) == self.K:
            self.ema_norms = list(sd["ema_norms"])

    def backward_and_merge(
        self,
        losses: list[torch.Tensor],
        actor_params: list[torch.nn.Parameter],
        clip_norm: float = 1.0,
        clip_elem: float = 0.1,
        shared_graph: bool = False,
    ) -> dict[str, float]:
        assert len(losses) == self.K
        raw_grads: list[torch.Tensor] = []
        raw_norms: list[float] = []

        for i, loss in enumerate(losses):
            grads = torch.autograd.grad(
                loss,
                actor_params,
                retain_graph=(shared_graph and (i < self.K - 1)),
                allow_unused=True,
            )
            g_flat = self._flatten_grads(grads, actor_params)
            n_cur = float(g_flat.norm(2).item())
            raw_grads.append(g_flat)
            raw_norms.append(n_cur)
            if self.ema_norms[i] is None:
                self.ema_norms[i] = max(n_cur, self.min_norm)
            else:
                self.ema_norms[i] = self.decay * float(self.ema_norms[i]) + (1.0 - self.decay) * n_cur

        # Step A: EMA gradient norm alignment (prevents dominant group from swallowing weaker group)
        ema_vals = [float(n) if n is not None else self.min_norm for n in self.ema_norms]
        mean_norm = sum(ema_vals) / float(self.K)
        aligned_grads = [
            g * (mean_norm / max(n_ema, self.min_norm))
            for g, n_ema in zip(raw_grads, ema_vals)
        ]

        # Step B: Pairwise PCGrad projection removing negative-cosine opposing components
        proj_grads = [g.clone() for g in aligned_grads]
        cos_list: list[float] = []
        conflict_count = 0
        eps = 1.0e-8

        for i in range(self.K):
            for j in range(self.K):
                if i == j:
                    continue
                dot = torch.dot(proj_grads[i], aligned_grads[j])
                if i < j:
                    denom = proj_grads[i].norm() * aligned_grads[j].norm() + eps
                    cos_list.append(float((dot / denom).item()))
                if float(dot.item()) < 0.0:
                    conflict_count += 1
                    proj_grads[i] = proj_grads[i] - (dot / (aligned_grads[j].pow(2).sum() + eps)) * aligned_grads[j]

        # Step C: Weighted merge -> write back to p.grad -> double clipping (ready for Muon.step())
        g_final = sum(w * g for w, g in zip(self.weights, proj_grads))
        assert isinstance(g_final, torch.Tensor)
        self._write_back_grads(g_final, actor_params)
        torch.nn.utils.clip_grad_norm_(actor_params, clip_norm)
        for p in actor_params:
            if p.grad is not None:
                p.grad.clamp_(-clip_elem, clip_elem)

        return {
            "diag/cos_g0_g1": cos_list[0] if cos_list else 1.0,
            "diag/pcgrad_triggered": float(conflict_count > 0),
            "diag/raw_norm_0": raw_norms[0],
            "diag/raw_norm_1": raw_norms[1] if len(raw_norms) > 1 else 0.0,
            "diag/raw_norm_ratio": raw_norms[0] / (raw_norms[1] + 1.0e-8) if len(raw_norms) > 1 else 1.0,
            "diag/final_grad_norm": float(g_final.norm(2).item()),
        }
