"""Muon and AdamW, matching mlx.optimizers (the recipe Pawn was trained with).

Muon orthogonalizes 2D updates with the quintic Newton-Schulz iteration from
Keller Jordan's Muon, using MLX's coefficients, momentum 0.95 and Nesterov.
AdamW uses betas (0.9, 0.999) and eps 1e-8. MLX Adam does not bias-correct
the moments; this copy does not either. Weight decay defaults to 0, as in train.py.

The learning-rate schedule is MLX's join of three linear pieces: warmup from 0,
a constant plateau, then linear decay over the final `decay_frac` of steps.
Step 0 uses the schedule value at 0 (learning rate 0 when warmup > 0). The
counter increments after the value is read, and bias correction, if enabled,
sees the incremented step, matching MLX's apply_gradients.
"""

import math
from collections.abc import Callable

import torch

Schedule = Callable[[int], float]


def linear_schedule(init: float, end: float, steps: int) -> Schedule:
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    def schedule(step: int) -> float:
        step = min(step, steps)
        if step == steps:
            return float(end)
        return float(step * ((end - init) / steps) + init)

    return schedule


def join_schedules(schedules: list[Schedule], boundaries: list[int]) -> Schedule:
    """MLX join_schedules: segment i+1 receives steps since boundary i."""
    if len(schedules) != len(boundaries) + 1:
        raise ValueError(f"{len(schedules)} schedules but {len(boundaries)} boundaries")

    def schedule(step: int) -> float:
        output = schedules[0](step)
        for boundary, segment in zip(boundaries, schedules[1:]):
            if step >= boundary:
                output = segment(step - boundary)
        return output

    return schedule


def pawn_schedule(base: float, steps: int, warmup: int, decay_frac: float) -> Schedule:
    """Warmup, constant, then linear decay over the final decay_frac of training."""
    decay_start = int(steps * (1 - decay_frac))
    if warmup < 1 or decay_start - warmup < 1 or steps - decay_start < 1:
        raise ValueError(
            f"schedule segments must be non-empty: steps={steps} warmup={warmup} decay_start={decay_start}"
        )
    warm = linear_schedule(0.0, base, warmup)
    const = linear_schedule(base, base, decay_start - warmup)
    decay = linear_schedule(base, 0.0, steps - decay_start)
    return join_schedules([warm, const, decay], [warmup, decay_start])


def uses_muon(name: str, ndim: int) -> bool:
    """Weight matrices inside blocks. Embeddings, norms, templates and heads stay on AdamW."""
    return name.startswith("blocks") and ndim == 2


def newton_schulz(x: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization. Matches mlx.optimizers.Muon."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    x = x / (torch.linalg.norm(x, keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        gram = b * gram + c * (gram @ gram)
        x = a * x + gram @ x
    if transposed:
        x = x.mT
    return x


class Muon:
    def __init__(
        self,
        learning_rate: float | Schedule,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.step_count = 0
        self.last_lr = 0.0
        self.state: dict[str, torch.Tensor] = {}

    def _lr(self) -> float:
        lr = self.learning_rate
        if callable(lr):
            return float(lr(self.step_count))
        return float(lr)

    @torch.no_grad()
    def step(self, params: dict[str, torch.Tensor], grads: dict[str, torch.Tensor]) -> None:
        lr = self._lr()
        self.last_lr = lr
        self.step_count += 1
        for name, grad in grads.items():
            param = params[name]
            g = grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * param
            v = self.state.get(name)
            if v is None:
                v = torch.zeros_like(param)
                self.state[name] = v
            v.mul_(self.momentum).add_(g, alpha=1.0 - self.momentum)
            if self.nesterov:
                update = g * (1.0 - self.momentum) + v * self.momentum
            else:
                update = v
            step_lr = lr
            if update.ndim >= 2:
                original = update.shape
                if update.ndim > 2:
                    update = update.reshape(update.shape[0], -1)
                update = newton_schulz(update, self.ns_steps)
                if len(original) > 2:
                    update = update.reshape(original)
                step_lr *= math.sqrt(max(1.0, update.shape[-2] / update.shape[-1]))
            param.add_(update, alpha=-step_lr)


class AdamW:
    """MLX AdamW. bias_correction defaults to False, unlike torch.optim.AdamW."""

    def __init__(
        self,
        learning_rate: float | Schedule,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        bias_correction: bool = False,
    ):
        self.learning_rate = learning_rate
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.bias_correction = bias_correction
        self.step_count = 0
        self.last_lr = 0.0
        self.state: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _lr(self) -> float:
        lr = self.learning_rate
        if callable(lr):
            return float(lr(self.step_count))
        return float(lr)

    @torch.no_grad()
    def step(self, params: dict[str, torch.Tensor], grads: dict[str, torch.Tensor]) -> None:
        lr = self._lr()
        self.last_lr = lr
        self.step_count += 1
        b1, b2 = self.betas
        for name, grad in grads.items():
            param = params[name]
            slot = self.state.get(name)
            if slot is None:
                m = torch.zeros_like(param)
                v = torch.zeros_like(param)
                self.state[name] = (m, v)
            else:
                m, v = slot
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            if self.bias_correction:
                step = self.step_count
                step_lr = lr / (1.0 - b1**step)
                denom = v.sqrt() * (1.0 - b2**step) ** -0.5 + self.eps
                update = m / denom
            else:
                step_lr = lr
                update = m / (v.sqrt() + self.eps)
            decayed = param * (1.0 - lr * self.weight_decay)
            param.copy_(decayed - step_lr * update)
