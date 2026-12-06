"""Turn token counts into a dollar estimate. This does not call Tinker."""

from __future__ import annotations

from dataclasses import dataclass

from llm_rl.config import RunConfig
from llm_rl.pricing import ModelPrice, model_price


@dataclass(frozen=True)
class CostEstimate:
    """Dollar figures are estimates from the pricing snapshot, not a bill."""

    model_id: str
    label: str
    prefill_tokens: int
    sample_tokens: int
    train_tokens: int
    billed_usd: float
    cached_group_usd: float
    paid_equivalent_model: str | None
    paid_equivalent_usd: float | None
    prefill_per_million: float
    sample_per_million: float
    train_per_million: float
    assumptions: tuple[str, ...]

    @property
    def billed_tokens(self) -> int:
        return self.prefill_tokens + self.sample_tokens + self.train_tokens

    def within_ceiling(self, ceiling_usd: float) -> bool:
        return self.billed_usd <= ceiling_usd


class CostCeilingError(RuntimeError):
    """The conservative estimate is above the ceiling and the run was not confirmed."""


def project_rl_tokens(cfg: RunConfig, prompt_tokens: int | None = None) -> tuple[int, int, int]:
    """Upper bound for a full run: every completion hits ``max_completion_tokens``.

    Train tokens are prompt + completion for every sample. Sampling prefill is
    counted once per sample, with no prompt-cache discount. SFT is separate.
    """
    prompt = cfg.assumed_prompt_tokens if prompt_tokens is None else prompt_tokens
    n = cfg.max_steps * cfg.groups_per_batch * cfg.group_size
    prefill = n * prompt
    sample = n * cfg.max_completion_tokens
    train = n * (prompt + cfg.max_completion_tokens)
    return prefill, sample, train


def project_step_billable(prompt_token_counts: list[int], group_size: int, max_completion_tokens: int) -> int:
    """Worst-case tokens for one RL step before any request is sent."""
    prefill = sum(prompt_token_counts) * group_size
    n = len(prompt_token_counts) * group_size
    sample = n * max_completion_tokens
    train = prefill + sample
    return prefill + sample + train


def _uncached_dollars(price: ModelPrice, prefill: int, sample: int, train: int) -> float:
    return (
        price.dollars(prefill, price.prefill_per_million)
        + price.dollars(sample, price.sample_per_million)
        + price.dollars(train, price.train_per_million)
    )


def _cached_group_dollars(
    price: ModelPrice, prefill: int, sample: int, train: int, group_size: int
) -> float:
    """Assume each group shares one prompt: one sample pays full prefill, the rest pay cached prefill."""
    if group_size < 1 or prefill < 0:
        raise ValueError("group_size and prefill must be positive")
    if prefill % group_size != 0:
        uncached = prefill
        cached = 0
    else:
        uncached = prefill // group_size
        cached = prefill - uncached
    return (
        price.dollars(uncached, price.prefill_per_million)
        + price.dollars(cached, price.cached_prefill_per_million)
        + price.dollars(sample, price.sample_per_million)
        + price.dollars(train, price.train_per_million)
    )


def estimate_tokens(
    model_id: str,
    prefill_tokens: int,
    sample_tokens: int,
    train_tokens: int,
    group_size: int,
) -> CostEstimate:
    if min(prefill_tokens, sample_tokens, train_tokens) < 0:
        raise ValueError("token counts must be >= 0")
    price = model_price(model_id)
    billed = _uncached_dollars(price, prefill_tokens, sample_tokens, train_tokens)
    cached = _cached_group_dollars(price, prefill_tokens, sample_tokens, train_tokens, group_size)
    equivalent_id = price.paid_equivalent_of
    equivalent_usd: float | None = None
    if equivalent_id is not None:
        other = model_price(equivalent_id)
        equivalent_usd = _uncached_dollars(other, prefill_tokens, sample_tokens, train_tokens)
    notes = [
        "estimate, not a bill and not a measurement of a live request",
        "billed_usd uses uncached prefill + sample + train at the snapshot rates",
        "cached_group_usd assumes the other samples in a group hit the prompt cache",
        "train tokens are counted as prompt length plus completion length",
        f"snapshot retrieved {__snapshot_date()} from the models.json URL in pricing_snapshot.json",
    ]
    if price.free:
        notes.append(
            "this id is the free tier: billed_usd is 0 in the snapshot. "
            "paid_equivalent_usd is what the paid Mini 64K id would cost for the same tokens. "
            "Free training still needs a prepaid account with a positive balance, and it is rate limited."
        )
    return CostEstimate(
        model_id=model_id,
        label="estimate",
        prefill_tokens=prefill_tokens,
        sample_tokens=sample_tokens,
        train_tokens=train_tokens,
        billed_usd=billed,
        cached_group_usd=cached,
        paid_equivalent_model=equivalent_id,
        paid_equivalent_usd=equivalent_usd,
        prefill_per_million=price.prefill_per_million,
        sample_per_million=price.sample_per_million,
        train_per_million=price.train_per_million,
        assumptions=tuple(notes),
    )


def __snapshot_date() -> str:
    from llm_rl.pricing import snapshot

    return str(snapshot()["retrieved"])


def estimate_run(cfg: RunConfig, prompt_tokens: int | None = None) -> CostEstimate:
    prefill, sample, train = project_rl_tokens(cfg, prompt_tokens)
    return estimate_tokens(cfg.model, prefill, sample, train, cfg.group_size)


def ceiling_blocks(estimate: CostEstimate, cfg: RunConfig) -> bool:
    return not estimate.within_ceiling(cfg.cost_ceiling_usd)


def require_under_ceiling(estimate: CostEstimate, cfg: RunConfig) -> None:
    if cfg.accept_estimated_cost:
        return
    if ceiling_blocks(estimate, cfg):
        raise CostCeilingError(
            f"Conservative estimate ${estimate.billed_usd:.4f} is above the ceiling "
            f"${cfg.cost_ceiling_usd:.4f} for {estimate.model_id}. "
            "This is an estimate. Pass --accept-estimated-cost to run anyway, "
            "or lower --steps / --groups / --group-size / --max-completion-tokens."
        )
