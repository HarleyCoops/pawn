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
    worst_case_usd: float | None = None
    worst_case_tokens: int | None = None

    @property
    def billed_tokens(self) -> int:
        return self.prefill_tokens + self.sample_tokens + self.train_tokens

    def ceiling_usd(self) -> float:
        """The figure the spend gate uses. Rambling to the completion cap is the conservative one."""
        if self.worst_case_usd is None:
            return self.billed_usd
        return self.worst_case_usd

    def within_ceiling(self, ceiling_usd: float) -> bool:
        return self.ceiling_usd() <= ceiling_usd


class CostCeilingError(RuntimeError):
    """The conservative estimate is above the ceiling and the run was not confirmed."""


def project_rl_tokens(
    cfg: RunConfig,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> tuple[int, int, int]:
    """Token plan for one run.

    The default completion length is the expected one-line move, not the cap.
    Pass ``completion_tokens=cfg.max_completion_tokens`` for the ramble case.
    Supervised warm-start tokens are train-only and always use the short move.
    """
    prompt = cfg.assumed_prompt_tokens if prompt_tokens is None else prompt_tokens
    completion = cfg.expected_completion_tokens if completion_tokens is None else completion_tokens
    n = cfg.max_steps * cfg.groups_per_batch * cfg.group_size
    prefill = n * prompt
    sample = n * completion
    train = n * (prompt + completion)
    train += cfg.sft_steps * cfg.groups_per_batch * (prompt + cfg.expected_completion_tokens)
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
    extra_assumptions: tuple[str, ...] = (),
    worst_case_usd: float | None = None,
    worst_case_tokens: int | None = None,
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
        *extra_assumptions,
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
        worst_case_usd=worst_case_usd,
        worst_case_tokens=worst_case_tokens,
    )


def __snapshot_date() -> str:
    from llm_rl.pricing import snapshot

    return str(snapshot()["retrieved"])


def estimate_run(cfg: RunConfig, prompt_tokens: int | None = None) -> CostEstimate:
    prefill, sample, train = project_rl_tokens(cfg, prompt_tokens)
    worst_prefill, worst_sample, worst_train = project_rl_tokens(
        cfg, prompt_tokens, completion_tokens=cfg.max_completion_tokens
    )
    price = model_price(cfg.model)
    worst_usd = _uncached_dollars(price, worst_prefill, worst_sample, worst_train)
    note = (
        f"headline tokens use prompt {cfg.assumed_prompt_tokens} "
        f"(high end of the 204-263 prompts measured on the free-tier smoke) "
        f"and {cfg.expected_completion_tokens} completion tokens for a finished one-line move. "
        f"worst_case_usd lets every RL sample hit the {cfg.max_completion_tokens}-token cap. "
        f"Includes {cfg.sft_steps} supervised warm-start step(s) at the short-move length."
    )
    return estimate_tokens(
        cfg.model,
        prefill,
        sample,
        train,
        cfg.group_size,
        extra_assumptions=(note,),
        worst_case_usd=worst_usd,
        worst_case_tokens=worst_prefill + worst_sample + worst_train,
    )


def ceiling_blocks(estimate: CostEstimate, cfg: RunConfig) -> bool:
    return not estimate.within_ceiling(cfg.cost_ceiling_usd)


def require_under_ceiling(estimate: CostEstimate, cfg: RunConfig) -> None:
    if cfg.accept_estimated_cost:
        return
    if ceiling_blocks(estimate, cfg):
        amount = estimate.ceiling_usd()
        raise CostCeilingError(
            f"Conservative estimate ${amount:.4f} is above the ceiling "
            f"${cfg.cost_ceiling_usd:.4f} for {estimate.model_id}. "
            "This is an estimate. Pass --accept-estimated-cost to run anyway, "
            "or lower --steps / --groups / --group-size / --max-completion-tokens."
        )
