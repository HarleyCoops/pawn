"""Prices and learning-rate starting points copied from public Tinker files.

The numbers are a snapshot (see ``pricing_snapshot.json``). A live run does
not ask Tinker what a token costs. Treat every dollar figure as an estimate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Literal

Objective = Literal["sft", "rl"]


class UnknownModelError(KeyError):
    """The model id is not in the pricing snapshot, so we refuse to guess a price."""


@dataclass(frozen=True)
class ModelPrice:
    model_id: str
    name: str
    total_params: int
    active_params: int
    context: str
    prefill_per_million: float
    cached_prefill_per_million: float
    sample_per_million: float
    train_per_million: float
    free: bool
    lr_multiplier: float
    paid_equivalent_of: str | None

    def dollars(self, tokens: int, per_million: float) -> float:
        return tokens * per_million / 1_000_000.0


@cache
def snapshot() -> dict[str, Any]:
    text = resources.files("llm_rl").joinpath("pricing_snapshot.json").read_text(encoding="utf-8")
    return json.loads(text)


def model_price(model_id: str) -> ModelPrice:
    models = snapshot()["models"]
    raw = models.get(model_id)
    if raw is None:
        known = ", ".join(sorted(models))
        raise UnknownModelError(
            f"No price for {model_id!r} in the snapshot from {snapshot()['retrieved']}. "
            f"Known ids: {known}. Refusing to assume this model is free."
        )
    return ModelPrice(
        model_id=model_id,
        name=raw["name"],
        total_params=int(raw["total_params"]),
        active_params=int(raw["active_params"]),
        context=raw["context"],
        prefill_per_million=float(raw["prefill_per_million"]),
        cached_prefill_per_million=float(raw["cached_prefill_per_million"]),
        sample_per_million=float(raw["sample_per_million"]),
        train_per_million=float(raw["train_per_million"]),
        free=bool(raw["free"]),
        lr_multiplier=float(raw["lr_multiplier"]),
        paid_equivalent_of=raw["paid_equivalent_of"],
    )


def _cookbook_sft_lr(model_id: str) -> tuple[float, str] | None:
    """Use the cookbook helper when it is installed. Import failure means 'not installed'."""
    try:
        from tinker_cookbook.hyperparam_utils import get_lr
    except ImportError:
        return None
    value = float(get_lr(model_id))
    return value, "tinker_cookbook.hyperparam_utils.get_lr"


def learning_rate(model_id: str, objective: Objective) -> tuple[float, str]:
    """AdamW LoRA starting point for SFT, or 0.1 times that for RL.

    The cookbook calls ``get_lr`` a sweep starting point, not a tuned value.
    The 0.1 factor is the Inkling skill's conservative RL start.
    """
    if objective != "sft" and objective != "rl":
        raise ValueError(f"objective must be 'sft' or 'rl', got {objective!r}")
    cooked = _cookbook_sft_lr(model_id)
    if cooked is not None:
        base, source = cooked
    else:
        price = model_price(model_id)
        base = float(snapshot()["reference_lr"]) * price.lr_multiplier
        source = (
            "snapshot of tinker_cookbook lr_multipliers.json "
            f"(reference_lr {snapshot()['reference_lr']} x multiplier {price.lr_multiplier} "
            f"for {model_id}, retrieved {snapshot()['retrieved']}). "
            "tinker_cookbook is not installed here, so get_lr() was not called."
        )
    if objective == "sft":
        return base, source
    factor = float(snapshot()["rl_lr_factor"])
    return base * factor, source + f" Then multiplied by rl_lr_factor {factor}."
