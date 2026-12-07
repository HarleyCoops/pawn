import unittest

import chess

from llm_rl.chess_scoring import RewardSpec, centipawn_loss, puzzle_move_ok, score
from llm_rl.full_run import FullRunConfig, main as full_run_main
from llm_rl.realdata import puzzle_record, rating_bin, split_puzzles

FEN = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
TABLE = {"d1d8": 99990, "d1d7": 300, "g1f1": 250}


class ScoringTests(unittest.TestCase):
    def test_best_move_gets_top_reward_and_zero_cpl(self) -> None:
        board = chess.Board(FEN)
        top = score(board, "d1d8", False, TABLE, RewardSpec())
        worse = score(board, "g1f1", False, TABLE, RewardSpec())
        self.assertTrue(top.best)
        self.assertEqual(top.cpl, 0.0)
        self.assertGreater(top.reward, worse.reward)
        self.assertEqual(centipawn_loss(TABLE, "g1f1"), 750.0)  # mate clamps to 1000

    def test_illegal_and_truncated_are_below_any_legal_move(self) -> None:
        board = chess.Board(FEN)
        spec = RewardSpec()
        worst_legal = 1.0 - 2.0 * 1.0
        self.assertLess(score(board, "e2e4", False, TABLE, spec).reward, worst_legal)
        self.assertEqual(score(board, "d1d8", True, TABLE, spec).status, "truncated")

    def test_any_mate_solves_a_puzzle_move(self) -> None:
        board = chess.Board(FEN)
        self.assertTrue(puzzle_move_ok(board, "d1d8", "d1d8", True))
        self.assertFalse(puzzle_move_ok(board, "d1d7", "d1d8", True))


class DataTests(unittest.TestCase):
    def test_puzzle_row_applies_the_opponent_move(self) -> None:
        row = {
            "PuzzleId": "0000D",
            "FEN": "5rk1/1p3ppp/pq3b2/8/8/1P1Q1N2/P4PPP/3R2K1 w - - 2 27",
            "Moves": "d3d6 f8d8 d6d8 f6d8",
            "Rating": "1460",
            "Themes": "advantage",
            "GameUrl": "https://lichess.org/F8M8OS71#53",
        }
        record = puzzle_record(row)
        assert record is not None
        self.assertEqual(chess.Board(record["fen"]).turn, chess.BLACK)
        self.assertEqual(record["solution"], ["f8d8", "d6d8", "f6d8"])
        self.assertEqual(record["rating_bin"], rating_bin(1460))

    def test_splits_are_disjoint_by_game(self) -> None:
        puzzles = []
        for i in range(60):
            board = chess.Board()
            puzzles.append({"fen": f"{i}" + board.fen(), "game_id": f"g{i % 30}", "rating_bin": i % 6})
        splits = split_puzzles(puzzles, {"test": 2, "val": 1, "train": 5}, 0)
        games = [set(r["game_id"] for r in splits[name]) for name in ("test", "val", "train")]
        self.assertFalse(games[0] & games[1] or games[0] & games[2] or games[1] & games[2])


class DriverTests(unittest.TestCase):
    def test_refuses_other_models(self) -> None:
        self.assertEqual(full_run_main(["--model", "thinkingmachines/Inkling-2-Mini:peft:65536:free"]), 2)

    def test_defaults_are_a_real_run(self) -> None:
        cfg = FullRunConfig()
        self.assertEqual(cfg.model, "thinkingmachines/Inkling-2-Small")
        self.assertGreaterEqual(cfg.rl_steps, 100)
        self.assertEqual(cfg.max_usd, 100.0)
