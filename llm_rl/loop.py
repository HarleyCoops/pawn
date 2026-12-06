"""One GRPO step: sample a group, center the rewards, update once.

Why this method: a chess reply is one short text action with a numeric score.
The samples from the same FEN are comparable, so the average of the group is
a baseline and we do not train a second value network. Tutorial 104 trains
that signal with the ``importance_sampling`` loss for one on-policy step.
PPO and CISPO clip the ratio between the training policy and the sampling
policy. With a single step the ratio is about 1, so the clip does nothing.
Those losses stay available on ``RunConfig.loss`` if you later take several
steps on the same samples.

The loop asks the trainer for a sampler, then for a gradient step. It does
not know whether the trainer is the mock or Tinker. It refuses to start a
step whose worst-case token count would pass ``max_tokens``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from llm_rl.advantages import group_advantages, is_degenerate
from llm_rl.config import RunConfig
from llm_rl.cost import project_step_billable
from llm_rl.data import Example
from llm_rl.datums import build_rl_datum
from llm_rl.prompts import user_prompt
from llm_rl.records import Completion, RenderedPrompt, RunSummary, StepRecord, TokenDatum
from llm_rl.rewards import StockfishAnalyser, score_reply


class Sampler(Protocol):
    async def sample(
        self,
        prompt: RenderedPrompt,
        num_samples: int,
        max_tokens: int,
        temperature: float,
    ) -> list[Completion]:
        """Draw ``num_samples`` replies for one prompt."""


class Trainer(Protocol):
    token_counter: str

    def render_prompt(self, user_text: str, effort: float) -> RenderedPrompt:
        """Turn the chess prompt into tokens. Must not call the training API."""

    async def open_sampler(self) -> Sampler:
        """Snapshot the current weights and return something that can sample."""

    async def forward_backward(self, datums: Sequence[TokenDatum], loss: str) -> dict:
        """Run the named loss. Return a dict that may contain metrics."""

    async def optim_step(self, learning_rate: float) -> None:
        """Apply the gradient from the last forward_backward."""


def _batch(examples: Sequence[Example], step: int, groups: int) -> list[Example]:
    if not examples:
        raise ValueError("no training examples")
    start = (step * groups) % len(examples)
    return [examples[(start + offset) % len(examples)] for offset in range(groups)]


def _loss_value(result: dict | object) -> float | None:
    metrics = result.get("metrics") if isinstance(result, dict) else getattr(result, "metrics", None)
    if not isinstance(metrics, dict) or "loss:sum" not in metrics:
        return None
    return float(metrics["loss:sum"])


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


async def run_grpo(
    examples: Sequence[Example],
    trainer: Trainer,
    cfg: RunConfig,
    learning_rate: float,
    analyser: StockfishAnalyser | None = None,
    spent_tokens: int = 0,
) -> RunSummary:
    summary = RunSummary(
        mode="unspecified",
        phase="rl",
        model=cfg.model,
        api_called=False,
        token_counter=trainer.token_counter,
        stopped_reason="completed",
    )
    spent = spent_tokens
    for step in range(cfg.max_steps):
        batch = _batch(examples, step, cfg.groups_per_batch)
        rendered = [trainer.render_prompt(user_prompt(example.board()), cfg.effort) for example in batch]
        projected = project_step_billable(
            [len(prompt.token_ids) for prompt in rendered],
            cfg.group_size,
            cfg.max_completion_tokens,
        )
        if spent + projected > cfg.max_tokens:
            summary.stopped_reason = "token_cap"
            summary.notes.append(
                f"step {step} was not started: spent {spent} + worst-case {projected} "
                f"is above max_tokens {cfg.max_tokens}"
            )
            break
        sampler = await trainer.open_sampler()
        rewards: list[float] = []
        legal_flags: list[bool] = []
        best_flags: list[bool] = []
        puzzle_flags: list[float] = []
        n_truncated = 0
        n_degenerate = 0
        datums: list[TokenDatum] = []
        prefill_tokens = 0
        sample_tokens = 0
        train_tokens = 0
        for example, prompt in zip(batch, rendered):
            completions = await sampler.sample(
                prompt,
                cfg.group_size,
                cfg.max_completion_tokens,
                cfg.temperature,
            )
            if len(completions) != cfg.group_size:
                raise RuntimeError(
                    f"sampler returned {len(completions)} completions, expected {cfg.group_size}"
                )
            prefill_tokens += len(prompt.token_ids) * len(completions)
            sample_tokens += sum(len(item.token_ids) for item in completions)
            board = example.board()
            parts = [
                score_reply(
                    board,
                    item.text,
                    example.lines,
                    example.puzzle_target,
                    cfg,
                    analyser,
                    truncated=item.truncated,
                )
                for item in completions
            ]
            n_truncated += sum(1 for item in completions if item.truncated)
            group_rewards = [part.total for part in parts]
            advantages = group_advantages(group_rewards, normalize_std=cfg.normalize_advantage_std)
            rewards.extend(group_rewards)
            for part in parts:
                legal_flags.append(part.status == "legal")
                if part.best_move is not None:
                    best_flags.append(part.best_move)
                if part.puzzle_hit is not None:
                    puzzle_flags.append(part.puzzle_hit)
            if is_degenerate(advantages):
                n_degenerate += 1
                continue
            for completion, advantage in zip(completions, advantages):
                datum = build_rl_datum(
                    prompt.token_ids,
                    completion.token_ids,
                    completion.logprobs,
                    advantage,
                )
                if datum is None:
                    continue
                datums.append(datum)
                train_tokens += len(prompt.token_ids) + len(completion.token_ids)
        loss_value: float | None = None
        if datums:
            result = await trainer.forward_backward(datums, cfg.loss)
            loss_value = _loss_value(result)
            await trainer.optim_step(learning_rate)
        spent += prefill_tokens + sample_tokens + train_tokens
        summary.steps.append(
            StepRecord(
                step=step,
                phase="rl",
                mean_reward=_mean(rewards),
                legal_rate=_mean([1.0 if flag else 0.0 for flag in legal_flags]),
                best_move_rate=_mean([1.0 if flag else 0.0 for flag in best_flags]),
                puzzle_hit_rate=_mean(puzzle_flags),
                n_groups=len(batch),
                n_degenerate=n_degenerate,
                n_datums=len(datums),
                prefill_tokens=prefill_tokens,
                sample_tokens=sample_tokens,
                train_tokens=train_tokens,
                loss=loss_value,
                n_truncated=n_truncated,
            )
        )
    return summary
