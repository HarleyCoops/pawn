"""Thin adapter over the Tinker SDK.

The chess loop speaks ``TokenDatum``. This file turns those rows into
``tinker.Datum`` and calls ``sample``, ``forward_backward``, and ``optim_step``
the way tutorial 104 and the SDK cheatsheet describe. Rendering goes through
the cookbook renderer so Inkling gets its effort message. Do not call
``tokenizer.encode`` on the prompt.

``connect`` is the only function that opens a session. It reads
``TINKER_API_KEY`` from the environment via ``ServiceClient`` and refuses to
run if that variable is missing. It never prints the key. This module does
not import ``tinker`` until ``connect`` runs, so the tests can import the
adapter with no SDK installed.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from llm_rl.datums import shift_supervised
from llm_rl.records import Completion, RenderedPrompt, TokenDatum


class MissingApiKeyError(RuntimeError):
    """TINKER_API_KEY is unset. The message must not contain a key."""


def require_api_key() -> None:
    key = os.environ.get("TINKER_API_KEY")
    if key is None or key.strip() == "":
        raise MissingApiKeyError(
            "TINKER_API_KEY is not set. Export it in the environment before a live run. "
            "This program does not take a key as an argument and does not read one from a file."
        )


def sampling_stop_sequences(renderer_stops: list[Any], newline_token: int | str | None) -> list[Any]:
    """Renderer end-of-turn stops, plus a newline when it has the same type.

    SamplingParams.stop is either all strings or all token ids. A mixed list
    is rejected, so a newline is added only when it matches the list we have.
    The newline is what ends a one-line UCI reply if the model does not emit
    the end-of-turn token immediately.
    """
    stops = list(renderer_stops)
    if newline_token is None:
        return stops
    if stops and all(isinstance(item, str) for item in stops):
        extra: int | str | None = newline_token if isinstance(newline_token, str) else None
    elif stops and all(isinstance(item, int) for item in stops):
        extra = newline_token if isinstance(newline_token, int) else None
    elif not stops:
        extra = newline_token
    else:
        extra = None
    if extra is not None and extra not in stops:
        stops.append(extra)
    return stops


def newline_token_from_tokenizer(tokenizer: Any) -> int | None:
    """One token id for a newline, or None if the tokenizer splits it or is missing."""
    if tokenizer is None:
        return None
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return None
    try:
        encoded = encode("\n", add_special_tokens=False)
    except TypeError:
        try:
            encoded = encode("\n")
        except Exception:
            return None
    except Exception:
        return None
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids", [])
    try:
        ids = [int(token) for token in encoded]
    except TypeError:
        return None
    if len(ids) == 1:
        return ids[0]
    return None


def termination_is_clean(termination: Any) -> bool:
    """True when the renderer saw a stop or EOS, not a cut-off thought."""
    if termination is None:
        return True
    flag = getattr(termination, "is_clean", None)
    if isinstance(flag, bool):
        return flag
    name = str(getattr(termination, "value", termination)).lower()
    return "malformed" not in name


def message_text(message: Any) -> str:
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                text = getattr(part, "text", "")
                parts.append(str(text))
        return "".join(parts)
    return "" if content is None else str(content)


def tokens_of_model_input(model_input: Any) -> list[int]:
    if isinstance(model_input, list):
        return [int(token) for token in model_input]
    to_ints = getattr(model_input, "to_ints", None)
    if callable(to_ints):
        return [int(token) for token in to_ints()]
    chunks = getattr(model_input, "chunks", None)
    if chunks is None:
        raise TypeError("model input has no token chunks")
    ids: list[int] = []
    for chunk in chunks:
        toks = getattr(chunk, "tokens", None)
        if toks is None:
            raise TypeError("chess prompts are text-only; got a non-text chunk")
        ids.extend(int(token) for token in toks)
    return ids


def _tensor(sdk: Any, values: list[float] | list[int], dtype: str) -> Any:
    return sdk.TensorData(data=list(values), dtype=dtype, shape=[len(values)])


def datum_to_sdk(datum: TokenDatum, sdk: Any, loss: str) -> Any:
    if loss == "cross_entropy":
        inputs = {
            "target_tokens": _tensor(sdk, datum.target_tokens, "int64"),
            "weights": _tensor(sdk, datum.weights, "float32"),
        }
    elif loss in {"importance_sampling", "ppo", "cispo", "dro"}:
        inputs = {
            "target_tokens": _tensor(sdk, datum.target_tokens, "int64"),
            "logprobs": _tensor(sdk, datum.logprobs, "float32"),
            "advantages": _tensor(sdk, datum.advantages, "float32"),
        }
    else:
        raise ValueError(f"unknown loss {loss!r}")
    return sdk.Datum(
        model_input=sdk.ModelInput.from_ints(datum.input_tokens),
        loss_fn_inputs=inputs,
    )


def _metric_dict(result: Any) -> dict:
    if isinstance(result, dict):
        return result
    metrics = getattr(result, "metrics", None)
    if isinstance(metrics, dict):
        return {"metrics": metrics}
    return {}


class TinkerSampler:
    def __init__(self, client: Any, renderer: Any, sdk: Any, newline_stop: bool = True) -> None:
        self.client = client
        self.renderer = renderer
        self.sdk = sdk
        # Evals turn this off so a model that thinks across lines can finish its turn.
        self.newline_stop = newline_stop

    async def sample(
        self,
        prompt: RenderedPrompt,
        num_samples: int,
        max_tokens: int,
        temperature: float,
    ) -> list[Completion]:
        if prompt.model_input is None:
            raise RuntimeError("live sampling needs the renderer ModelInput, not a raw encode")
        renderer_stops = list(self.renderer.get_stop_sequences())
        newline = "\n" if renderer_stops and all(isinstance(item, str) for item in renderer_stops) else None
        if newline is None:
            newline_id = newline_token_from_tokenizer(getattr(self.renderer, "tokenizer", None))
            newline = newline_id
        if not self.newline_stop:
            newline = None
        params = self.sdk.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=sampling_stop_sequences(renderer_stops, newline),
        )
        result = await self.client.sample(
            prompt=prompt.model_input,
            num_samples=num_samples,
            sampling_params=params,
        )
        completions: list[Completion] = []
        for sequence in result.sequences:
            tokens = [int(token) for token in sequence.tokens]
            logprobs = [float(value) for value in sequence.logprobs]
            parsed, termination = self.renderer.parse_response(tokens)
            clean = termination_is_clean(termination)
            # Unfinished thoughts are scored as empty. The raw decode can contain
            # a move-shaped fragment, and training on that fragment is what made
            # later samples run to the cap without a finished move.
            text = message_text(parsed) if clean else ""
            completions.append(
                Completion(
                    text=text,
                    token_ids=tokens,
                    logprobs=logprobs,
                    truncated=not clean,
                )
            )
        return completions


class TinkerTrainer:
    """SDK-backed trainer. Construct with fakes in tests, or with ``connect`` for a live run."""

    token_counter = "tinker-renderer"

    def __init__(self, training_client: Any, renderer: Any, sdk: Any) -> None:
        self.training_client = training_client
        self.renderer = renderer
        self.sdk = sdk

    @classmethod
    async def connect(cls, model: str, lora_rank: int) -> TinkerTrainer:
        require_api_key()
        # Optional dependency. Importing it here keeps `estimate` and the tests
        # usable on a machine that has not installed tinker.
        import tinker
        from tinker_cookbook import model_info
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        service = tinker.ServiceClient()
        client = await service.create_lora_training_client(base_model=model, rank=lora_rank)
        tokenizer = get_tokenizer(model)
        renderer = get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
        return cls(client, renderer, tinker)

    def render_prompt(self, user_text: str, effort: float) -> RenderedPrompt:
        messages = [{"role": "user", "content": user_text}]
        model_input = self.renderer.build_generation_prompt(messages, effort=effort)
        return RenderedPrompt(
            text=user_text,
            token_ids=tokens_of_model_input(model_input),
            model_input=model_input,
        )

    async def open_sampler(self) -> TinkerSampler:
        sampling_client = await self.training_client.save_weights_and_get_sampling_client()
        return TinkerSampler(sampling_client, self.renderer, self.sdk)

    async def forward_backward(self, datums: Sequence[TokenDatum], loss: str) -> dict:
        payload = [datum_to_sdk(datum, self.sdk, loss) for datum in datums]
        result = await self.training_client.forward_backward(payload, loss)
        return _metric_dict(result)

    async def optim_step(self, learning_rate: float) -> None:
        params = self.sdk.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95)
        await self.training_client.optim_step(params)

    def supervised_token_count(self, user_text: str, assistant_text: str, effort: float) -> int:
        model_input, _weights = self._supervised_example(user_text, assistant_text, effort)
        return len(tokens_of_model_input(model_input))

    async def supervised_step(
        self,
        pairs: Sequence[tuple[str, str]],
        learning_rate: float,
        effort: float,
    ) -> tuple[int, float | None]:
        datums: list[TokenDatum] = []
        train_tokens = 0
        for user_text, assistant_text in pairs:
            model_input, weights = self._supervised_example(user_text, assistant_text, effort)
            token_ids = tokens_of_model_input(model_input)
            weight_list = _as_floats(weights)
            datums.append(shift_supervised(token_ids, weight_list))
            train_tokens += len(token_ids)
        if not datums:
            return 0, None
        result = await self.forward_backward(datums, "cross_entropy")
        await self.optim_step(learning_rate)
        metrics = result.get("metrics", {})
        loss = metrics.get("loss:sum") if isinstance(metrics, dict) else None
        return train_tokens, None if loss is None else float(loss)

    def _supervised_example(self, user_text: str, assistant_text: str, effort: float) -> tuple[Any, Any]:
        messages = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        return self.renderer.build_supervised_example(messages, effort=effort)


def _as_floats(weights: Any) -> list[float]:
    if hasattr(weights, "tolist"):
        weights = weights.tolist()
    return [float(value) for value in weights]
