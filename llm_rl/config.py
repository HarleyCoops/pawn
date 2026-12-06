"""Run settings. The default model is paid Inkling 2 Small, with a tight cap.

Inkling 2 Mini's free id is ``free_smoke_config``. It still has a step cap and
a token cap. Free means the snapshot price is zero, not that the loop is unbounded.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_rl.records import LossName

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Small"
FREE_SMOKE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

_LOSSES: frozenset[str] = frozenset({"importance_sampling", "ppo", "cispo", "dro"})


class CapError(ValueError):
    """A requested step count or token budget is above the hard cap."""


@dataclass(frozen=True)
class RunConfig:
    model: str = DEFAULT_MODEL
    lora_rank: int = 32
    max_steps: int = 2
    hard_max_steps: int = 2
    max_tokens: int = 25_000
    hard_max_tokens: int = 25_000
    groups_per_batch: int = 2
    group_size: int = 4
    # Room for one line plus the end-of-turn token. The free smoke showed that
    # 64 tokens was enough for a short first answer and too small once the
    # model started a reasoning trace: every later sample hit the cap.
    max_completion_tokens: int = 128
    # High end of the prompt lengths measured on the free-tier smoke (204-263).
    assumed_prompt_tokens: int = 263
    # A finished UCI line plus the end token. Not the cap.
    expected_completion_tokens: int = 8
    # One supervised step on the bare move before RL, so sampling starts in format.
    sft_steps: int = 1
    hard_max_sft_steps: int = 2
    temperature: float = 1.0
    eval_temperature: float = 0.0
    effort: float = 0.0
    loss: LossName = "importance_sampling"
    normalize_advantage_std: bool = False
    illegal_reward: float = -1.0
    # Added when the whole reply is the UCI move, with no other words.
    format_bonus: float = 0.5
    quality_weight: float = 1.0
    puzzle_weight: float = 1.0
    puzzle_reward: bool = False
    quality_tau: float = 0.02
    eval_fraction: float = 0.2
    seed: int = 0
    cost_ceiling_usd: float = 0.25
    accept_estimated_cost: bool = False
    use_stockfish: bool = False
    stockfish_depth: int = 6
    stockfish_path: str = "stockfish"

    def __post_init__(self) -> None:
        validate_config(self)


def free_smoke_config() -> RunConfig:
    """Mini free-tier settings. More room than Small, still capped. Billed price is $0."""
    return RunConfig(
        model=FREE_SMOKE_MODEL,
        max_steps=4,
        hard_max_steps=4,
        max_tokens=100_000,
        hard_max_tokens=100_000,
    )


def validate_config(cfg: RunConfig) -> None:
    if cfg.max_steps < 1:
        raise CapError("max_steps must be at least 1")
    if cfg.hard_max_steps < 1:
        raise CapError("hard_max_steps must be at least 1")
    if cfg.max_steps > cfg.hard_max_steps:
        raise CapError(
            f"max_steps {cfg.max_steps} is above hard_max_steps {cfg.hard_max_steps}. "
            "Raise --hard-max-steps on purpose if you want a longer run."
        )
    if cfg.max_tokens < 1:
        raise CapError("max_tokens must be at least 1")
    if cfg.hard_max_tokens < 1:
        raise CapError("hard_max_tokens must be at least 1")
    if cfg.max_tokens > cfg.hard_max_tokens:
        raise CapError(
            f"max_tokens {cfg.max_tokens} is above hard_max_tokens {cfg.hard_max_tokens}. "
            "Raise --hard-max-tokens on purpose if you want a larger budget."
        )
    if cfg.groups_per_batch < 1:
        raise ValueError("groups_per_batch must be at least 1")
    if cfg.group_size < 2:
        raise ValueError("group_size must be at least 2 so a group has something to compare")
    if cfg.max_completion_tokens < 1:
        raise ValueError("max_completion_tokens must be at least 1")
    if cfg.assumed_prompt_tokens < 1:
        raise ValueError("assumed_prompt_tokens must be at least 1")
    if cfg.expected_completion_tokens < 1:
        raise ValueError("expected_completion_tokens must be at least 1")
    if cfg.sft_steps < 0:
        raise ValueError("sft_steps must be >= 0")
    if cfg.hard_max_sft_steps < 0:
        raise CapError("hard_max_sft_steps must be >= 0")
    if cfg.sft_steps > cfg.hard_max_sft_steps:
        raise CapError(
            f"sft_steps {cfg.sft_steps} is above hard_max_sft_steps {cfg.hard_max_sft_steps}. "
            "Raise --hard-max-sft-steps on purpose if you want a longer warm-start."
        )
    if cfg.lora_rank < 1:
        raise ValueError("lora_rank must be at least 1")
    if not 0.0 <= cfg.effort < 1.0:
        raise ValueError("Inkling effort must be in [0.0, 1.0)")
    if cfg.temperature < 0.0 or cfg.eval_temperature < 0.0:
        raise ValueError("temperature must be >= 0")
    if cfg.loss not in _LOSSES:
        raise ValueError(f"loss must be one of {sorted(_LOSSES)}, got {cfg.loss!r}")
    if not 0.0 < cfg.eval_fraction < 1.0:
        raise ValueError("eval_fraction must be between 0 and 1")
    if cfg.quality_tau <= 0.0:
        raise ValueError("quality_tau must be positive")
    if cfg.cost_ceiling_usd < 0.0:
        raise ValueError("cost_ceiling_usd must be >= 0")
    if cfg.stockfish_depth < 1:
        raise ValueError("stockfish_depth must be at least 1")
