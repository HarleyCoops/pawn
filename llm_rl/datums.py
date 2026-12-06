"""Build the shifted token rows Tinker's losses expect.

Documented layout (Loss Functions and the SDK cheatsheet): the input is the
full sequence without the last token, and the target is the full sequence
without the first token. Prompt positions get a zero advantage (RL) or a zero
weight (SFT). Completion positions carry the group advantage, or weight 1.
"""

from __future__ import annotations

from llm_rl.records import TokenDatum


def build_rl_datum(
    prompt_tokens: list[int],
    completion_tokens: list[int],
    completion_logprobs: list[float],
    advantage: float,
) -> TokenDatum | None:
    if len(prompt_tokens) < 1 or len(completion_tokens) < 1:
        return None
    if len(completion_logprobs) != len(completion_tokens):
        return None
    full = list(prompt_tokens) + list(completion_tokens)
    n_prefix = len(prompt_tokens) - 1
    logprobs = [0.0] * n_prefix + [float(value) for value in completion_logprobs]
    advantages = [0.0] * n_prefix + [float(advantage)] * len(completion_tokens)
    datum = TokenDatum(
        input_tokens=full[:-1],
        target_tokens=full[1:],
        logprobs=logprobs,
        advantages=advantages,
    )
    _check_rl(datum)
    return datum


def build_sft_datum(prompt_tokens: list[int], completion_tokens: list[int]) -> TokenDatum | None:
    """Mask the prompt. Used by the mock client, which has no chat renderer."""
    if len(prompt_tokens) < 1 or len(completion_tokens) < 1:
        return None
    full = list(prompt_tokens) + list(completion_tokens)
    n_prefix = len(prompt_tokens) - 1
    weights = [0.0] * n_prefix + [1.0] * len(completion_tokens)
    datum = TokenDatum(
        input_tokens=full[:-1],
        target_tokens=full[1:],
        weights=weights,
    )
    _check_sft(datum)
    return datum


def shift_supervised(token_ids: list[int], weights: list[float]) -> TokenDatum:
    """Shift a renderer-built supervised example.

    ``weights[i]`` lines up with ``token_ids[i]`` in the full sequence. The
    first weight is dropped because that token is never a target. This matches
    ``datum_from_model_input_weights`` in the cookbook for a text-only sequence.
    """
    if len(token_ids) < 2:
        raise ValueError("need at least 2 tokens to shift a supervised example")
    if len(weights) != len(token_ids):
        raise ValueError("weights must line up with token_ids")
    datum = TokenDatum(
        input_tokens=list(token_ids[:-1]),
        target_tokens=list(token_ids[1:]),
        weights=[float(value) for value in weights[1:]],
    )
    _check_sft(datum)
    return datum


def _check_rl(datum: TokenDatum) -> None:
    n = len(datum.input_tokens)
    if not (n == len(datum.target_tokens) == len(datum.logprobs) == len(datum.advantages)):
        raise RuntimeError("RL datum fields must share one length")


def _check_sft(datum: TokenDatum) -> None:
    n = len(datum.input_tokens)
    if not (n == len(datum.target_tokens) == len(datum.weights)):
        raise RuntimeError("SFT datum fields must share one length")
