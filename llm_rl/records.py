"""Small data objects shared by the loop, the mock client, and the Tinker adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


SplitName = Literal["train", "eval"]
MoveStatus = Literal["legal", "illegal", "unparseable"]
LossName = Literal["importance_sampling", "ppo", "cispo", "dro"]


@dataclass(frozen=True)
class RenderedPrompt:
    """A user message turned into tokens.

    ``text`` is the chess prompt we wrote. ``token_ids`` is what the sampler
    will read. ``model_input`` is the Tinker object when a renderer built it.
    The mock client leaves ``model_input`` empty.
    """

    text: str
    token_ids: list[int]
    model_input: Any = None


@dataclass(frozen=True)
class Completion:
    text: str
    token_ids: list[int]
    logprobs: list[float]
    # True when the renderer did not see a clean end-of-turn. A UCI string
    # inside an unfinished thought is not a finished move.
    truncated: bool = False


@dataclass(frozen=True)
class TokenDatum:
    """One training row, already shifted by one token.

    Lengths of ``input_tokens``, ``target_tokens``, and whichever of
    ``logprobs`` / ``advantages`` / ``weights`` the loss uses are equal.
    """

    input_tokens: list[int]
    target_tokens: list[int]
    logprobs: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedMove:
    status: MoveStatus
    uci: str | None


@dataclass(frozen=True)
class RewardParts:
    total: float
    status: MoveStatus
    uci: str | None
    quality: float | None
    puzzle_hit: float | None
    best_move: bool | None
    exact_format: bool = False


@dataclass
class StepRecord:
    step: int
    phase: str
    mean_reward: float | None
    legal_rate: float | None
    best_move_rate: float | None
    puzzle_hit_rate: float | None
    n_groups: int
    n_degenerate: int
    n_datums: int
    prefill_tokens: int
    sample_tokens: int
    train_tokens: int
    loss: float | None = None
    n_truncated: int = 0

    @property
    def billed_tokens(self) -> int:
        return self.prefill_tokens + self.sample_tokens + self.train_tokens


@dataclass
class RunSummary:
    mode: str
    phase: str
    model: str
    api_called: bool
    token_counter: str
    stopped_reason: str
    steps: list[StepRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def billed_tokens(self) -> int:
        return sum(step.billed_tokens for step in self.steps)
