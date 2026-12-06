"""A stand-in trainer that never touches the network.

Token ids are UTF-8 bytes. That is not Inkling's tokenizer. Dollar figures
computed from these counts only exercise the cost formula.

The sampler does not read the updated weights. A mock run will not show the
reward rising just because ``optim_step`` was called.
"""

from __future__ import annotations

from collections.abc import Sequence

from llm_rl.datums import build_sft_datum
from llm_rl.records import Completion, RenderedPrompt, TokenDatum


class ByteCodec:
    def render_prompt(self, user_text: str, effort: float) -> RenderedPrompt:
        # The effort value is part of the mock text so a test can see it was passed.
        # The live renderer, not this string, writes Inkling's effort message.
        text = f"effort={effort:.2f}\n{user_text}"
        return RenderedPrompt(text=text, token_ids=list(text.encode("utf-8")))

    def completion(self, text: str, max_tokens: int) -> Completion:
        raw = text.encode("utf-8")[:max_tokens]
        clipped = raw.decode("utf-8", errors="ignore")
        ids = list(clipped.encode("utf-8"))
        return Completion(text=clipped, token_ids=ids, logprobs=[-0.25] * len(ids))


def legal_moves_from_prompt(text: str) -> list[str]:
    for line in text.splitlines():
        if line.startswith("Legal moves:"):
            return line.split(":", 1)[1].split()
    return []


class MockSampler:
    """Four kinds of reply so a group usually contains more than one reward."""

    def __init__(self, codec: ByteCodec, temperature: float) -> None:
        self.codec = codec
        self.temperature = temperature

    async def sample(
        self,
        prompt: RenderedPrompt,
        num_samples: int,
        max_tokens: int,
        temperature: float,
    ) -> list[Completion]:
        moves = legal_moves_from_prompt(prompt.text)
        first = moves[0] if moves else "e2e4"
        second = moves[1] if len(moves) > 1 else first
        replies: list[Completion] = []
        for index in range(num_samples):
            if temperature == 0.0:
                text = first
            else:
                kind = index % 4
                if kind == 0:
                    text = first
                elif kind == 1:
                    text = second
                elif kind == 2:
                    text = "hello"
                else:
                    text = "a1a1"
            replies.append(self.codec.completion(text, max_tokens))
        return replies


class MockTrainer:
    token_counter = "mock-utf8-bytes"

    def __init__(self) -> None:
        self.codec = ByteCodec()
        self.sampler_opens = 0
        self.forward_calls: list[tuple[str, list[TokenDatum]]] = []
        self.optim_calls: list[float] = []
        self.sft_calls: list[list[tuple[str, str]]] = []

    def render_prompt(self, user_text: str, effort: float) -> RenderedPrompt:
        return self.codec.render_prompt(user_text, effort)

    async def open_sampler(self) -> MockSampler:
        self.sampler_opens += 1
        return MockSampler(self.codec, temperature=1.0)

    async def forward_backward(self, datums: Sequence[TokenDatum], loss: str) -> dict:
        self.forward_calls.append((loss, list(datums)))
        return {"metrics": {"loss:sum": float(len(datums))}}

    async def optim_step(self, learning_rate: float) -> None:
        self.optim_calls.append(learning_rate)

    def supervised_token_count(self, user_text: str, assistant_text: str, effort: float) -> int:
        prompt = self.codec.render_prompt(user_text, effort)
        completion = self.codec.completion(assistant_text, max_tokens=10_000)
        return len(prompt.token_ids) + len(completion.token_ids)

    async def supervised_step(
        self,
        pairs: Sequence[tuple[str, str]],
        learning_rate: float,
        effort: float,
    ) -> tuple[int, float | None]:
        datums: list[TokenDatum] = []
        train_tokens = 0
        for user_text, assistant_text in pairs:
            prompt = self.codec.render_prompt(user_text, effort)
            completion = self.codec.completion(assistant_text, max_tokens=10_000)
            datum = build_sft_datum(prompt.token_ids, completion.token_ids)
            if datum is None:
                continue
            datums.append(datum)
            train_tokens += len(prompt.token_ids) + len(completion.token_ids)
        self.sft_calls.append(list(pairs))
        if not datums:
            return 0, None
        result = await self.forward_backward(datums, "cross_entropy")
        await self.optim_step(learning_rate)
        metrics = result.get("metrics", {})
        loss = metrics.get("loss:sum")
        return train_tokens, None if loss is None else float(loss)
