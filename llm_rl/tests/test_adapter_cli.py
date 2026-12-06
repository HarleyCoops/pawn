import io
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from llm_rl.cli import decide_mode, main
from llm_rl.config import DEFAULT_MODEL, RunConfig
from llm_rl.data import Example, build_examples, load_lichess, load_puzzles, puzzle_position_keys
from llm_rl.datums import build_rl_datum
from llm_rl.loop import run_grpo
from llm_rl.mock_client import MockTrainer, legal_moves_from_prompt
from llm_rl.sft import run_sft
from llm_rl.tinker_client import (
    MissingApiKeyError,
    TinkerTrainer,
    datum_to_sdk,
    newline_token_from_tokenizer,
    require_api_key,
    sampling_stop_sequences,
    termination_is_clean,
    tokens_of_model_input,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SENTINEL = "sk-test-DO-NOT-PRINT-9430"


class _Chunk:
    def __init__(self, tokens: list[int]) -> None:
        self.tokens = tokens
        self.length = len(tokens)


class _ModelInput:
    def __init__(self, text: str, tokens: list[int]) -> None:
        self.text = text
        self.chunks = [_Chunk(tokens)]
        self.length = len(tokens)


class _Tensor:
    def __init__(self, data, dtype, shape) -> None:
        self.data = list(data)
        self.dtype = dtype
        self.shape = list(shape)


class _Datum:
    def __init__(self, model_input, loss_fn_inputs) -> None:
        self.model_input = model_input
        self.loss_fn_inputs = loss_fn_inputs


class _Params:
    def __init__(self, max_tokens=None, temperature=None, stop=None, learning_rate=None, beta1=None, beta2=None):
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.stop = stop
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2


class _SDK:
    TensorData = _Tensor
    Datum = _Datum
    SamplingParams = _Params
    AdamParams = _Params

    class ModelInput:
        @staticmethod
        def from_ints(tokens):
            return list(tokens)


class _Sequence:
    def __init__(self, text: str) -> None:
        raw = list(text.encode("utf-8"))
        self.tokens = raw
        self.logprobs = [-0.2] * len(raw)


class _SampleResult:
    def __init__(self, sequences) -> None:
        self.sequences = sequences


class _SamplingClient:
    def __init__(self) -> None:
        self.calls = []

    async def sample(self, prompt, num_samples, sampling_params):
        self.calls.append(sampling_params)
        moves = legal_moves_from_prompt(prompt.text)
        texts = [
            moves[0] if moves else "e2e4",
            moves[1] if len(moves) > 1 else "a1a1",
            "hello",
            "a1a1",
        ]
        return _SampleResult([_Sequence(texts[i % 4]) for i in range(num_samples)])


class _TrainingClient:
    def __init__(self) -> None:
        self.forward = []
        self.optim = []
        self.sampler = _SamplingClient()

    async def save_weights_and_get_sampling_client(self):
        return self.sampler

    def forward_backward(self, data, loss_fn):
        self.forward.append((loss_fn, data))

        async def inner():
            return {"metrics": {"loss:sum": 1.25}}

        return inner()

    def optim_step(self, params):
        self.optim.append(params)

        async def inner():
            return None

        return inner()


class _Renderer:
    def __init__(self) -> None:
        self.efforts = []

    def build_generation_prompt(self, messages, effort):
        self.efforts.append(effort)
        text = messages[0]["content"]
        return _ModelInput(text, list(f"effort={effort:.2f}\n{text}".encode("utf-8")))

    def get_stop_sequences(self):
        return ["<stop>"]

    def parse_response(self, tokens):
        return {"role": "assistant", "content": bytes(tokens).decode("utf-8")}, "ok"

    def build_supervised_example(self, messages, effort):
        self.efforts.append(effort)
        return _ModelInput("sft", [1, 2, 3, 4]), [0.0, 0.0, 1.0, 1.0]


class StopTests(unittest.TestCase):
    def test_newline_matches_the_stop_type(self) -> None:
        self.assertEqual(sampling_stop_sequences(["<stop>"], "\n"), ["<stop>", "\n"])
        self.assertEqual(sampling_stop_sequences([7], 10), [7, 10])
        self.assertEqual(sampling_stop_sequences([7], "\n"), [7])

    def test_malformed_termination_is_not_clean(self) -> None:
        self.assertFalse(termination_is_clean("MALFORMED"))
        self.assertTrue(termination_is_clean("stop_sequence"))

        class Clean:
            is_clean = False

        self.assertFalse(termination_is_clean(Clean()))

    def test_newline_token_is_a_single_id(self) -> None:
        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [13] if text == "\n" else [1, 2]

        self.assertEqual(newline_token_from_tokenizer(Tok()), 13)
        self.assertIsNone(newline_token_from_tokenizer(None))


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def test_missing_key_message_has_no_secret(self) -> None:
        old = os.environ.pop("TINKER_API_KEY", None)
        try:
            with self.assertRaises(MissingApiKeyError) as caught:
                require_api_key()
            self.assertNotIn("sk-", str(caught.exception))
        finally:
            if old is not None:
                os.environ["TINKER_API_KEY"] = old

    def test_sdk_datum_shape(self) -> None:
        datum = build_rl_datum([9, 8, 7], [1, 2], [-0.1, -0.3], -0.25)
        assert datum is not None
        wrapped = datum_to_sdk(datum, _SDK, "importance_sampling")
        self.assertEqual(wrapped.model_input, datum.input_tokens)
        self.assertEqual(wrapped.loss_fn_inputs["advantages"].data, datum.advantages)
        self.assertEqual(wrapped.loss_fn_inputs["logprobs"].dtype, "float32")
        self.assertEqual(wrapped.loss_fn_inputs["target_tokens"].dtype, "int64")
        self.assertNotIn("weights", wrapped.loss_fn_inputs)

    async def test_fake_sdk_drives_the_loop(self) -> None:
        puzzles, _skipped = load_puzzles(FIXTURES / "puzzles_sample.csv", 0.2, 0)
        positions, _report = load_lichess(
            FIXTURES / "lichess_sample.jsonl",
            puzzle_position_keys(puzzles),
            0.2,
            0,
        )
        train, _held, _scored = build_examples(positions, puzzles, False)
        client = _TrainingClient()
        renderer = _Renderer()
        trainer = TinkerTrainer(client, renderer, _SDK)
        cfg = RunConfig(max_steps=1, hard_max_steps=1, max_tokens=100_000, hard_max_tokens=100_000)
        summary = await run_grpo(train, trainer, cfg, learning_rate=0.00004275)
        self.assertFalse(summary.api_called)
        self.assertEqual(len(client.optim), 1)
        self.assertEqual(client.optim[0].learning_rate, 0.00004275)
        self.assertEqual(client.optim[0].beta1, 0.9)
        self.assertEqual(client.forward[0][0], "importance_sampling")
        sdk_datum = client.forward[0][1][0]
        advantages = sdk_datum.loss_fn_inputs["advantages"].data
        self.assertIn(0.0, advantages)
        self.assertEqual(client.sampler.calls[0].stop, ["<stop>", "\n"])
        self.assertEqual(renderer.efforts[0], 0.0)
        self.assertGreater(summary.steps[0].n_datums, 0)
        ids = tokens_of_model_input(renderer.build_generation_prompt([{"role": "user", "content": "hi"}], effort=0.0))
        self.assertGreater(len(ids), 0)

    async def test_supervised_shift_goes_through_the_adapter(self) -> None:
        trainer = TinkerTrainer(_TrainingClient(), _Renderer(), _SDK)
        example = Example(
            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            lines=(),
            puzzle_target="e2e4",
            source="puzzle",
            split="train",
        )
        cfg = RunConfig(max_steps=1, hard_max_steps=1)
        summary = await run_sft([example], trainer, cfg, learning_rate=0.0004275)
        client = trainer.training_client
        self.assertEqual(client.forward[0][0], "cross_entropy")
        weights = client.forward[0][1][0].loss_fn_inputs["weights"].data
        self.assertEqual(weights, [0.0, 1.0, 1.0])
        self.assertEqual(summary.steps[0].n_datums, cfg.groups_per_batch)
        self.assertEqual(summary.steps[0].train_tokens, 4 * cfg.groups_per_batch)
        self.assertIsInstance(client.forward[0][1][0].model_input, list)


class CliTests(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(argv)
        return code, buf.getvalue()

    def test_decide_mode(self) -> None:
        self.assertEqual(decide_mode(False, False, False, False), "refuse")
        self.assertEqual(decide_mode(False, False, True, True), "estimate")
        self.assertEqual(decide_mode(False, False, False, True), "mock")
        self.assertEqual(decide_mode(True, False, False, False), "estimate")
        self.assertEqual(decide_mode(True, True, False, False), "live")

    def test_estimate_and_mock_do_not_call_the_api(self) -> None:
        old = os.environ.pop("TINKER_API_KEY", None)
        try:
            code, out = self._run(["estimate"])
            self.assertEqual(code, 0)
            self.assertIn("thinkingmachines/Inkling-2-Small", out)
            self.assertIn("billed_usd_estimate", out)
            self.assertNotIn(SENTINEL, out)
            code, out = self._run(["estimate", "--smoke-free"])
            self.assertEqual(code, 0)
            self.assertIn("thinkingmachines/Inkling-2-Mini:peft:65536:free", out)
            self.assertIn('"billed_usd_estimate": 0.0', out)
            code, out = self._run(["estimate", "--steps", "50"])
            self.assertEqual(code, 2)
            self.assertIn("hard_max_steps", out)
            code, out = self._run(
                [
                    "train",
                    "--mock",
                    "--data",
                    str(FIXTURES / "lichess_sample.jsonl"),
                    "--puzzles",
                    str(FIXTURES / "puzzles_sample.csv"),
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn('"api_called": false', out)
            self.assertIn('"mode": "mock"', out)
            self.assertIn("mock-utf8-bytes", out)
            code, out = self._run(["train"])
            self.assertEqual(code, 2)
            self.assertIn("TINKER_API_KEY", out)
            self.assertIn('"api_called": false', out)
        finally:
            if old is not None:
                os.environ["TINKER_API_KEY"] = old

    def test_a_set_key_is_not_printed_and_spend_is_patched(self) -> None:
        old = os.environ.get("TINKER_API_KEY")
        os.environ["TINKER_API_KEY"] = SENTINEL
        called: list[str] = []

        async def fake_connect(model: str, lora_rank: int) -> MockTrainer:
            called.append(model)
            return MockTrainer()

        try:
            code, out = self._run(["estimate"])
            self.assertEqual(code, 0)
            self.assertNotIn(SENTINEL, out)
            with patch.object(TinkerTrainer, "connect", fake_connect):
                code, out = self._run(
                    [
                        "train",
                        "--spend",
                        "--data",
                        str(FIXTURES / "lichess_sample.jsonl"),
                        "--puzzles",
                        str(FIXTURES / "puzzles_sample.csv"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(called, [DEFAULT_MODEL])
            self.assertNotIn(SENTINEL, out)
            self.assertIn('"api_called": true', out)
            self.assertIn("mock-utf8-bytes", out)
        finally:
            if old is None:
                os.environ.pop("TINKER_API_KEY", None)
            else:
                os.environ["TINKER_API_KEY"] = old
