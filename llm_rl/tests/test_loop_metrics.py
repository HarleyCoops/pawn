import unittest
from pathlib import Path

import chess

from llm_rl.advantages import group_advantages, is_degenerate
from llm_rl.config import RunConfig
from llm_rl.cost import project_step_billable
from llm_rl.data import Example, build_examples, load_lichess, load_puzzles, puzzle_position_keys
from llm_rl.datums import build_rl_datum, build_sft_datum, shift_supervised
from llm_rl.loop import run_grpo
from llm_rl.metrics import puzzle_accuracy, puzzle_solved, score_policy_on_examples
from llm_rl.mock_client import MockTrainer
from llm_rl.prompts import user_prompt
from llm_rl.records import Completion
from llm_rl.sft import run_sft

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class MathTests(unittest.TestCase):
    def test_advantages_center_and_skip_a_flat_group(self) -> None:
        values = group_advantages([1.0, 0.0, 0.0, -1.0])
        self.assertAlmostEqual(sum(values), 0.0)
        self.assertFalse(is_degenerate(values))
        flat = group_advantages([0.2, 0.2, 0.2])
        self.assertTrue(is_degenerate(flat))
        scaled = group_advantages([1.0, 0.0], normalize_std=True)
        self.assertAlmostEqual(sum(scaled), 0.0)
        self.assertGreater(abs(scaled[0]), abs(group_advantages([1.0, 0.0])[0]))

    def test_datum_shift(self) -> None:
        datum = build_rl_datum([10, 11, 12], [4, 5], [-0.2, -0.4], 0.5)
        self.assertIsNotNone(datum)
        assert datum is not None
        self.assertEqual(datum.input_tokens, [10, 11, 12, 4])
        self.assertEqual(datum.target_tokens, [11, 12, 4, 5])
        self.assertEqual(datum.logprobs, [0.0, 0.0, -0.2, -0.4])
        self.assertEqual(datum.advantages, [0.0, 0.0, 0.5, 0.5])
        self.assertIsNone(build_rl_datum([10], [], [], 1.0))
        self.assertIsNone(build_rl_datum([10], [4], [-0.2, -0.2], 1.0))
        sft = build_sft_datum([10, 11], [4, 5])
        assert sft is not None
        self.assertEqual(sft.weights, [0.0, 1.0, 1.0])
        shifted = shift_supervised([1, 2, 3, 4], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(shifted.input_tokens, [1, 2, 3])
        self.assertEqual(shifted.target_tokens, [2, 3, 4])
        self.assertEqual(shifted.weights, [0.0, 1.0, 1.0])


class LoopTests(unittest.IsolatedAsyncioTestCase):
    def _examples(self) -> list[Example]:
        puzzles, _skipped = load_puzzles(FIXTURES / "puzzles_sample.csv", 0.2, 0)
        positions, _report = load_lichess(
            FIXTURES / "lichess_sample.jsonl",
            puzzle_position_keys(puzzles),
            0.2,
            0,
        )
        train, _held, _scored = build_examples(positions, puzzles, puzzle_reward=False)
        self.assertGreater(len(train), 0)
        return train

    async def test_mock_loop_updates_once_per_step_and_stops_on_the_token_cap(self) -> None:
        train = self._examples()
        trainer = MockTrainer()
        cfg = RunConfig(puzzle_reward=False)
        summary = await run_grpo(train, trainer, cfg, learning_rate=0.00004275)
        self.assertEqual(summary.stopped_reason, "completed")
        self.assertEqual(len(summary.steps), cfg.max_steps)
        self.assertEqual(trainer.sampler_opens, cfg.max_steps)
        self.assertEqual(len(trainer.optim_calls), cfg.max_steps)
        self.assertEqual(trainer.optim_calls[0], 0.00004275)
        self.assertTrue(all(loss == "importance_sampling" for loss, _datums in trainer.forward_calls))
        self.assertGreater(summary.steps[0].n_datums, 0)
        self.assertLess(summary.steps[0].legal_rate or 0.0, 1.0)
        self.assertGreater(summary.steps[0].legal_rate or 0.0, 0.0)
        self.assertEqual(summary.token_counter, "mock-utf8-bytes")
        prompts = [
            trainer.render_prompt(user_prompt(example.board()), cfg.effort)
            for example in train[: cfg.groups_per_batch]
        ]
        projected = project_step_billable(
            [len(prompt.token_ids) for prompt in prompts],
            cfg.group_size,
            cfg.max_completion_tokens,
        )
        tight = RunConfig(max_steps=2, hard_max_steps=2, max_tokens=projected, hard_max_tokens=projected)
        capped = MockTrainer()
        capped_summary = await run_grpo(train, capped, tight, learning_rate=0.01)
        self.assertEqual(len(capped.optim_calls), 1)
        self.assertEqual(capped_summary.stopped_reason, "token_cap")
        self.assertLess(capped_summary.billed_tokens, projected * 2)

    async def test_flat_rewards_do_not_call_the_optimizer(self) -> None:
        example = Example(
            fen=chess.STARTING_FEN,
            lines=(),
            puzzle_target=None,
            source="test",
            split="train",
        )

        class FlatTrainer(MockTrainer):
            async def open_sampler(self):
                self.sampler_opens += 1
                return self

            async def sample(self, prompt, num_samples, max_tokens, temperature):
                return [
                    Completion(text="hello", token_ids=[1, 2], logprobs=[-0.1, -0.2])
                    for _ in range(num_samples)
                ]

        trainer = FlatTrainer()
        cfg = RunConfig()
        summary = await run_grpo([example], trainer, cfg, learning_rate=0.01)
        self.assertEqual(trainer.optim_calls, [])
        self.assertEqual(summary.steps[0].n_degenerate, cfg.groups_per_batch)
        self.assertEqual(summary.steps[0].n_datums, 0)
        self.assertEqual(summary.steps[0].mean_reward, cfg.illegal_reward)

    async def test_sft_uses_cross_entropy_on_the_best_move(self) -> None:
        train = self._examples()
        trainer = MockTrainer()
        cfg = RunConfig()
        summary = await run_sft(train, trainer, cfg, learning_rate=0.0004275)
        self.assertEqual(summary.phase, "sft")
        self.assertGreater(summary.steps[0].train_tokens, 0)
        self.assertEqual(summary.steps[0].prefill_tokens, 0)
        self.assertEqual(summary.steps[0].sample_tokens, 0)
        loss, datums = trainer.forward_calls[0]
        self.assertEqual(loss, "cross_entropy")
        self.assertTrue(any(weight == 0.0 for weight in datums[0].weights))
        self.assertTrue(any(weight == 1.0 for weight in datums[0].weights))
        rendered = bytes(datums[0].input_tokens).decode("utf-8", errors="ignore")
        self.assertIn("effort=0.00", rendered)


class MetricTests(unittest.TestCase):
    def test_puzzle_protocol_and_best_move(self) -> None:
        puzzles, _skipped = load_puzzles(FIXTURES / "puzzles_sample.csv", 0.5, 1)
        table: dict[str, str] = {}
        for puzzle in puzzles:
            board = chess.Board(puzzle.fen)
            for ply, move in enumerate(puzzle.moves):
                if ply % 2 == 1:
                    table[board.fen()] = move
                board.push_uci(move)

        def perfect(board: chess.Board) -> str:
            return table[board.fen()]

        report = puzzle_accuracy(puzzles, perfect)
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["pawn_puzzle_reported"], 0.746)

        def wrong(board: chess.Board) -> str:
            return "hello"

        self.assertFalse(puzzle_solved(puzzles[0], wrong))
        missed = puzzle_accuracy(puzzles, wrong)
        self.assertEqual(missed["accuracy"], 0.0)

        positions, _report = load_lichess(
            FIXTURES / "lichess_sample.jsonl",
            set(),
            0.01,
            0,
        )
        # Fraction 0.01 keeps almost everything in train. Build eval examples directly.
        examples = [
            Example(fen=item.fen, lines=item.lines, puzzle_target=None, source="lichess", split="eval")
            for item in positions
        ]

        def best(board: chess.Board) -> str:
            return examples[0].lines[0].uci if board.fen() == examples[0].fen else "hello"

        # Score only the first position with a policy that plays its best move,
        # and the rest with garbage, by splitting the call.
        one = score_policy_on_examples(examples[:1], lambda board: examples[0].lines[0].uci)
        self.assertEqual(one["legal_move_rate"], 1.0)
        self.assertEqual(one["best_move_match"], 1.0)
        self.assertEqual(one["pawn_best_move_reported"], 0.539)
        none = score_policy_on_examples(examples[:1], lambda board: "hello")
        self.assertEqual(none["legal_move_rate"], 0.0)
        self.assertEqual(none["best_move_match"], 0.0)
        del best
