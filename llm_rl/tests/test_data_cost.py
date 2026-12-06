import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import chess

from llm_rl.config import DEFAULT_MODEL, FREE_SMOKE_MODEL, CapError, RunConfig, free_smoke_config
from llm_rl.cost import estimate_run, estimate_tokens, project_rl_tokens
from llm_rl.data import build_examples, load_lichess, load_puzzles, puzzle_position_keys, split_name
from llm_rl.pricing import UnknownModelError, learning_rate, model_price

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


class SplitTests(unittest.TestCase):
    def test_fraction_and_stability(self) -> None:
        self.assertEqual(split_name("same", 0.2, 1), split_name("same", 0.2, 1))
        self.assertNotEqual(split_name("same", 0.2, 1), split_name("same", 0.2, 2))
        n = 2000
        evals = sum(1 for i in range(n) if split_name(str(i), 0.2, 0) == "eval")
        self.assertAlmostEqual(evals / n, 0.2, delta=0.05)

    def test_fixture_splits_are_disjoint_and_puzzles_are_removed(self) -> None:
        puzzles, skipped = load_puzzles(FIXTURES / "puzzles_sample.csv", 0.2, 0)
        self.assertEqual(skipped, 0)
        self.assertGreaterEqual(len(puzzles), 4)
        keys = puzzle_position_keys(puzzles)
        positions, report = load_lichess(FIXTURES / "lichess_sample.jsonl", keys, 0.2, 0)
        self.assertGreater(report.lichess_puzzle_excluded, 0)
        self.assertGreater(report.lichess_kept, 0)
        train_keys = {chess.Board(item.fen).fen().split()[0] for item in positions if item.split == "train"}
        eval_keys = {chess.Board(item.fen).fen().split()[0] for item in positions if item.split == "eval"}
        self.assertTrue(train_keys.isdisjoint(eval_keys))
        for puzzle in puzzles:
            self.assertNotIn(puzzle.fen.split()[0], train_keys | eval_keys)
        train, held, scored = build_examples(positions, puzzles, puzzle_reward=False)
        self.assertTrue(all(item.split == "train" for item in train))
        self.assertTrue(all(item.split == "eval" for item in held))
        self.assertEqual(len(scored), len(puzzles))
        train_reward, _held, scored_reward = build_examples(positions, puzzles, puzzle_reward=True)
        self.assertTrue(any(item.source == "puzzle" for item in train_reward))
        self.assertLess(len(scored_reward), len(puzzles))
        scored_ids = {puzzle.puzzle_id for puzzle in scored_reward}
        train_ids = {item.puzzle_id for item in train_reward if item.puzzle_id}
        self.assertTrue(scored_ids.isdisjoint(train_ids))

    def test_bad_rows_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            puzzles = folder / "puzzles.csv"
            puzzles.write_text(
                "PuzzleId,FEN,Moves,Rating\n"
                "ok,8/8/8/8/8/8/8/4K2k w - - 0 1,a2a3 a1a2,100\n"
                "bad,not-a-fen,e2e4 e7e5,100\n",
                encoding="utf-8",
            )
            # The "ok" row is not a legal position. Both rows should skip or the legal one stays.
            loaded, skipped = load_puzzles(puzzles, 0.5, 0)
            self.assertGreaterEqual(skipped, 1)
            evals = folder / "evals.jsonl"
            evals.write_text("{not json}\n" + json.dumps({"fen": chess.STARTING_FEN, "evals": []}) + "\n", encoding="utf-8")
            _positions, report = load_lichess(evals, set(), 0.5, 0)
            self.assertGreaterEqual(report.lichess_skipped, 2)


class CostTests(unittest.TestCase):
    def test_default_is_small_and_the_estimate_uses_published_rates(self) -> None:
        cfg = RunConfig()
        self.assertEqual(cfg.model, DEFAULT_MODEL)
        self.assertEqual(cfg.model, "thinkingmachines/Inkling-2-Small")
        price = model_price(cfg.model)
        self.assertEqual(price.prefill_per_million, 0.30)
        self.assertEqual(price.sample_per_million, 1.00)
        self.assertEqual(price.train_per_million, 1.50)
        self.assertEqual(price.total_params, 594_000_000_000)
        self.assertEqual(price.active_params, 17_000_000_000)
        self.assertFalse(price.free)
        prefill, sample, train = project_rl_tokens(cfg)
        n = cfg.max_steps * cfg.groups_per_batch * cfg.group_size
        self.assertEqual(cfg.assumed_prompt_tokens, 263)
        self.assertEqual(cfg.expected_completion_tokens, 8)
        self.assertEqual(cfg.max_completion_tokens, 128)
        self.assertEqual(prefill, n * cfg.assumed_prompt_tokens)
        self.assertEqual(sample, n * cfg.expected_completion_tokens)
        sft_train = cfg.sft_steps * cfg.groups_per_batch * (
            cfg.assumed_prompt_tokens + cfg.expected_completion_tokens
        )
        self.assertEqual(
            train,
            n * (cfg.assumed_prompt_tokens + cfg.expected_completion_tokens) + sft_train,
        )
        estimate = estimate_run(cfg)
        expected = (
            prefill * 0.30 / 1_000_000
            + sample * 1.00 / 1_000_000
            + train * 1.50 / 1_000_000
        )
        self.assertAlmostEqual(estimate.billed_usd, expected)
        self.assertEqual(estimate.label, "estimate")
        self.assertLess(estimate.billed_usd, cfg.cost_ceiling_usd)
        self.assertLess(estimate.billed_tokens, cfg.max_tokens)
        uncached = prefill // cfg.group_size
        cached = prefill - uncached
        cached_usd = (
            uncached * 0.30 / 1_000_000
            + cached * 0.03 / 1_000_000
            + sample * 1.00 / 1_000_000
            + train * 1.50 / 1_000_000
        )
        self.assertAlmostEqual(estimate.cached_group_usd, cached_usd)
        self.assertLess(estimate.cached_group_usd, estimate.billed_usd)
        self.assertIsNotNone(estimate.worst_case_usd)
        assert estimate.worst_case_usd is not None
        self.assertGreater(estimate.worst_case_usd, estimate.billed_usd)
        self.assertLess(estimate.worst_case_usd, cfg.cost_ceiling_usd)
        self.assertLess(estimate.worst_case_tokens or 0, cfg.max_tokens)

    def test_free_smoke_bills_zero_and_shows_a_paid_equivalent(self) -> None:
        cfg = free_smoke_config()
        self.assertEqual(cfg.model, FREE_SMOKE_MODEL)
        self.assertIn(":free", cfg.model)
        estimate = estimate_run(cfg)
        self.assertEqual(estimate.billed_usd, 0.0)
        self.assertEqual(estimate.paid_equivalent_model, "thinkingmachines/Inkling-2-Mini")
        prefill, sample, train = project_rl_tokens(cfg)
        expected = prefill * 0.15 / 1_000_000 + sample * 0.50 / 1_000_000 + train * 0.75 / 1_000_000
        self.assertAlmostEqual(estimate.paid_equivalent_usd, expected)
        self.assertGreater(expected, 0.0)

    def test_longer_context_small_is_more_expensive_to_train(self) -> None:
        self.assertEqual(model_price("thinkingmachines/Inkling-2-Small:peft:262144").train_per_million, 3.0)

    def test_unknown_model_is_refused(self) -> None:
        with self.assertRaises(UnknownModelError):
            estimate_tokens("thinkingmachines/not-a-model", 10, 10, 10, 2)

    def test_caps_and_learning_rate_snapshot(self) -> None:
        with self.assertRaises(CapError):
            replace(RunConfig(), max_steps=9)
        with self.assertRaises(CapError):
            RunConfig(max_tokens=100_000)
        with self.assertRaises(ValueError):
            RunConfig(effort=1.0)
        with self.assertRaises(ValueError):
            RunConfig(group_size=1)
        lr, source = learning_rate(DEFAULT_MODEL, "rl")
        self.assertAlmostEqual(lr, 0.00075 * 0.57 * 0.1)
        # Installed tinker-cookbook reports get_lr; otherwise the snapshot string is used.
        # Both multiply by rl_lr_factor 0.1. The numeric value is the check that matters.
        self.assertTrue("get_lr" in source or "snapshot" in source)
        self.assertIn("rl_lr_factor", source)
        sft, _source = learning_rate(FREE_SMOKE_MODEL, "sft")
        self.assertAlmostEqual(sft, 0.00075 * 0.72)
