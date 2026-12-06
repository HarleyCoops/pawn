"""Short supervised warm-start on the best move, for comparison with RL.

The mock client masks the prompt and trains the UCI string with cross-entropy.
The live client renders the same chat at the same effort the sampler will use,
because Inkling was trained with an effort message and a raw ``encode`` call
would be the wrong tokens. This file only runs the loop. It does not claim
the mock policy changed: the mock sampler ignores the weight update.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from llm_rl.config import RunConfig
from llm_rl.data import Example
from llm_rl.prompts import user_prompt
from llm_rl.records import RunSummary, StepRecord
from llm_rl.rewards import best_ucis


class SftTrainer(Protocol):
    token_counter: str

    def supervised_token_count(self, user_text: str, assistant_text: str, effort: float) -> int:
        """Local token count for the budget check. Must not call the training API."""

    async def supervised_step(
        self,
        pairs: Sequence[tuple[str, str]],
        learning_rate: float,
        effort: float,
    ) -> tuple[int, float | None]:
        """One cross-entropy update. Returns train tokens and an optional loss."""


def sft_pairs(examples: Sequence[Example]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for example in examples:
        board = example.board()
        if example.puzzle_target:
            target = example.puzzle_target
        elif example.lines:
            tops = best_ucis(example.lines, board.fen())
            if not tops:
                continue
            target = sorted(tops)[0]
        else:
            continue
        pairs.append((user_prompt(board), target))
    return pairs


def _batch(pairs: Sequence[tuple[str, str]], step: int, groups: int) -> list[tuple[str, str]]:
    if not pairs:
        raise ValueError("no supervised pairs")
    start = (step * groups) % len(pairs)
    return [pairs[(start + offset) % len(pairs)] for offset in range(groups)]


async def run_sft(
    examples: Sequence[Example],
    trainer: SftTrainer,
    cfg: RunConfig,
    learning_rate: float,
    spent_tokens: int = 0,
) -> RunSummary:
    pairs = sft_pairs(examples)
    summary = RunSummary(
        mode="unspecified",
        phase="sft",
        model=cfg.model,
        api_called=False,
        token_counter=trainer.token_counter,
        stopped_reason="completed",
        notes=[
            "SFT target is one UCI line and nothing else, at the same effort used for sampling. "
            "That is the warm-start that keeps the reply inside the completion cap."
        ],
    )
    if not pairs:
        summary.stopped_reason = "no_targets"
        return summary
    spent = spent_tokens
    for step in range(cfg.max_steps):
        batch = _batch(pairs, step, cfg.groups_per_batch)
        projected = sum(trainer.supervised_token_count(user, assistant, cfg.effort) for user, assistant in batch)
        if spent + projected > cfg.max_tokens:
            summary.stopped_reason = "token_cap"
            summary.notes.append(
                f"SFT step {step} was not started: spent {spent} + {projected} "
                f"is above max_tokens {cfg.max_tokens}"
            )
            break
        train_tokens, loss_value = await trainer.supervised_step(batch, learning_rate, cfg.effort)
        spent += train_tokens
        summary.steps.append(
            StepRecord(
                step=step,
                phase="sft",
                mean_reward=None,
                legal_rate=None,
                best_move_rate=None,
                puzzle_hit_rate=None,
                n_groups=len(batch),
                n_degenerate=0,
                n_datums=len(batch),
                prefill_tokens=0,
                sample_tokens=0,
                train_tokens=train_tokens,
                loss=loss_value,
            )
        )
    return summary
