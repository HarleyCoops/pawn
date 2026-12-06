"""Group-relative advantages.

GRPO (Shao et al., DeepSeekMath, 2024) scores several samples of the same
prompt and uses the other samples as the baseline. Tinker tutorial 104 and
``tinker_cookbook.rl.data_processing.compute_advantages`` both implement that
baseline as ``reward - mean(rewards in the group)``. They do not divide by the
standard deviation. The paper does. Dividing by a tiny standard deviation
blows the advantage up when a group almost agrees, so the default here matches
Tinker and leaves the division behind a flag.
"""

from __future__ import annotations

import math


def group_advantages(rewards: list[float], normalize_std: bool = False, eps: float = 1e-8) -> list[float]:
    if not rewards:
        raise ValueError("a group needs at least one reward")
    mean = sum(rewards) / len(rewards)
    centered = [reward - mean for reward in rewards]
    if not normalize_std:
        return centered
    variance = sum(value * value for value in centered) / len(centered)
    std = math.sqrt(variance)
    if std < eps:
        return [0.0 for _ in centered]
    return [value / std for value in centered]


def is_degenerate(advantages: list[float], tol: float = 1e-8) -> bool:
    """True when every advantage is ~0, so the group has no learning signal."""
    return all(abs(value) <= tol for value in advantages)
