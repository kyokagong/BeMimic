"""Zero-sync GPU running statistics and loss-spike guards (wm_guard / v_guard)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningMeanStd(nn.Module):
    """Exponential/Welford running normalizer stored as buffers for checkpointing."""

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1.0e-4, momentum: float | None = 0.01) -> None:
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_f32 = x.detach().float()
        if x_f32.numel() == 0:
            return
        if self.mean.ndim == 0:
            batch_mean = x_f32.mean()
            batch_var = x_f32.var(unbiased=False)
            batch_count = float(x_f32.numel())
        else:
            flat = x_f32.reshape(-1, *self.mean.shape)
            batch_mean = flat.mean(dim=0)
            batch_var = flat.var(dim=0, unbiased=False)
            batch_count = float(flat.shape[0])

        if self.count.item() < 1.0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var.clamp_min(self.eps))
            self.count.fill_(batch_count)
            return

        if self.momentum is not None:
            m = self.momentum
            self.mean.lerp_(batch_mean, m)
            self.var.lerp_(batch_var.clamp_min(self.eps), m)
            self.count.add_(batch_count)
        else:
            tot = self.count.item() + batch_count
            delta = batch_mean - self.mean
            new_mean = self.mean + delta * (batch_count / tot)
            m_a = self.var * self.count.item()
            m_b = batch_var * batch_count
            m2 = m_a + m_b + delta.pow(2) * (self.count.item() * batch_count / tot)
            self.mean.copy_(new_mean)
            self.var.copy_((m2 / tot).clamp_min(self.eps))
            self.count.fill_(tot)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var.clamp_min(self.eps))

    def normalize(
        self,
        x: torch.Tensor,
        center: bool = True,
        clip: float | None = 10.0,
        min_std: float = 0.25,
    ) -> torch.Tensor:
        denom = self.std.clamp_min(min_std).to(x.dtype)
        y = (x - self.mean.to(x.dtype)) / denom if center else x / denom
        if clip is not None:
            y = y.clamp(-clip, clip)
        return y


class ScalarGuardEMA(nn.Module):
    """GPU-resident EMA loss tracker for zero-sync spike guards (wm_guard=5, v_guard=5)."""

    def __init__(self, decay: float = 0.99, mult: float = 5.0, warmup_steps: int = 50) -> None:
        super().__init__()
        self.decay = decay
        self.mult = mult
        self.warmup_steps = warmup_steps
        self.register_buffer("ema_loss", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("skipped", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def check_and_update(self, loss: torch.Tensor) -> torch.Tensor:
        """Returns scalar float mask (1.0 = accept update, 0.0 = skip spike) without CPU sync."""
        val = loss.detach().float()
        finite = torch.isfinite(val)
        safe_val = torch.where(finite, val, self.ema_loss)
        in_warmup = self.steps < self.warmup_steps
        threshold = self.mult * self.ema_loss.clamp_min(1.0e-6)
        ok = finite & (in_warmup | (safe_val <= threshold))

        # Update EMA only when accepted (or first step)
        first = self.steps == 0
        updated_ema = torch.where(first, safe_val, self.decay * self.ema_loss + (1.0 - self.decay) * safe_val)
        self.ema_loss.copy_(torch.where(ok, updated_ema, self.ema_loss))
        self.steps.add_(1)
        self.skipped.add_(torch.where(ok, torch.zeros_like(self.skipped), torch.ones_like(self.skipped)))
        return ok.float()
