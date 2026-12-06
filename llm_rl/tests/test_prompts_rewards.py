import math
import shutil
import unittest
from pathlib import Path

import chess

from llm_rl.config import RunConfig
from llm_rl.prompts import parse_model_move, user_prompt
from llm_rl.rewards import (
    StockfishAnalyser,
    cp_to_wp,
    lines_from_eval,
    puzzle_hit,
    quality_from_analyser,
    quality_from_gap,
    score_reply,
    stm_wp,
)


def _stockfish_path() -> str | None:
    found = shutil.which("stockfish")
    if found:
        return found
    fallback = Path("/usr/games/stockfish")
    if fallback.is_file():
        return str(fallback)
    return None


class PromptTests(unittest.TestCase):
    def test_prompt_contains_fen_and_legal_moves(self) -> None:
        board = chess.Board()
        text = user_prompt(board)
        self.assertIn(board.fen(), text)
        self.assertIn("e2e4", text)
        self.assertIn("Side to move: white", text)
        self.assertTrue(text.startswith("Your entire reply is one line"))

    def test_uci_in_prose_and_case(self) -> None:
        board = chess.Board()
        parsed = parse_model_move(board, "I choose E2E4.\n")
        self.assertEqual(parsed.status, "legal")
        self.assertEqual(parsed.uci, "e2e4")

    def test_first_uci_token_wins(self) -> None:
        board = chess.Board()
        parsed = parse_model_move(board, "e2e4 or d2d4")
        self.assertEqual(parsed.uci, "e2e4")

    def test_illegal_uci_is_not_unparseable(self) -> None:
        board = chess.Board()
        parsed = parse_model_move(board, "a1a1")
        self.assertEqual(parsed.status, "illegal")
        self.assertEqual(parsed.uci, "a1a1")

    def test_empty_and_words(self) -> None:
        board = chess.Board()
        self.assertEqual(parse_model_move(board, "   ").status, "unparseable")
        self.assertEqual(parse_model_move(board, "hello there").status, "unparseable")

    def test_promotion_and_san_fallback(self) -> None:
        board = chess.Board("8/P7/8/8/8/8/8/4K2k w - - 0 1")
        self.assertIn("a7a8q", [move.uci() for move in board.legal_moves])
        parsed = parse_model_move(board, "```\na7a8q\n```")
        self.assertEqual(parsed.status, "legal")
        self.assertEqual(parsed.uci, "a7a8q")
        san = parse_model_move(board, "The move is a8=Q.")
        self.assertEqual(san.status, "legal")
        self.assertEqual(san.uci, "a7a8q")

    def test_king_takes_rook_castling(self) -> None:
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        parsed = parse_model_move(board, "e1h1")
        self.assertEqual(parsed.status, "legal")
        self.assertEqual(parsed.uci, "e1g1")


class RewardTests(unittest.TestCase):
    def test_gap_matches_temperature(self) -> None:
        self.assertEqual(quality_from_gap(0.5, 0.5, 0.02), 1.0)
        self.assertAlmostEqual(quality_from_gap(0.48, 0.5, 0.02), math.exp(-1.0))
        self.assertEqual(quality_from_gap(None, 0.5, 0.02), 0.0)

    def test_cp_curve_and_black_flip(self) -> None:
        self.assertAlmostEqual(cp_to_wp(0), 0.5)
        self.assertGreater(cp_to_wp(100), 0.5)
        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
        self.assertAlmostEqual(stm_wp(cp_to_wp(100), fen), 1.0 - cp_to_wp(100))

    def test_black_to_move_prefers_the_lower_white_score(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")
        legal = sorted(move.uci() for move in board.legal_moves)
        lines = lines_from_eval(
            {"pvs": [{"cp": -80, "line": legal[0]}, {"cp": -40, "line": legal[1]}]},
            board,
        )
        self.assertEqual(lines[0].uci, legal[0])
        cfg = RunConfig()
        best = score_reply(board, legal[0], lines, None, cfg)
        worse = score_reply(board, legal[1], lines, None, cfg)
        self.assertEqual(best.best_move, True)
        self.assertEqual(best.quality, 1.0)
        self.assertLess(worse.quality or 0.0, 1.0)
        self.assertGreater(worse.total, -1.0)

    def test_penalties_and_missing_line(self) -> None:
        board = chess.Board()
        lines = lines_from_eval(
            {"pvs": [{"cp": 30, "line": "e2e4"}, {"cp": 10, "line": "d2d4"}]},
            board,
        )
        cfg = RunConfig()
        illegal = score_reply(board, "a1a1", lines, None, cfg)
        missing = score_reply(board, "hello", lines, None, cfg)
        other = score_reply(board, "a2a3", lines, None, cfg)
        self.assertEqual(illegal.total, -1.0)
        self.assertEqual(illegal.status, "illegal")
        self.assertEqual(missing.status, "unparseable")
        self.assertEqual(missing.total, -1.0)
        self.assertEqual(other.quality, 0.0)
        self.assertEqual(other.best_move, False)

    def test_puzzle_hit_includes_any_mate(self) -> None:
        board = chess.Board("7k/8/6K1/8/5Q2/8/8/8 w - - 0 1")
        mating = None
        for move in board.legal_moves:
            trial = board.copy(stack=False)
            trial.push(move)
            if trial.is_checkmate():
                mating = move.uci()
                break
        self.assertIsNotNone(mating)
        assert mating is not None
        self.assertEqual(puzzle_hit(board, mating, "a2a3"), 1.0)
        quiet = next(move.uci() for move in board.legal_moves if move.uci() != mating)
        self.assertEqual(puzzle_hit(board, quiet, mating), 0.0)
        cfg = RunConfig(puzzle_reward=True)
        parts = score_reply(board, mating, (), mating, cfg)
        self.assertEqual(parts.puzzle_hit, 1.0)
        self.assertEqual(parts.total, cfg.puzzle_weight + cfg.format_bonus)

    def test_truncated_text_is_not_a_move_and_exact_format_pays_extra(self) -> None:
        board = chess.Board()
        lines = lines_from_eval({"pvs": [{"cp": 30, "line": "e2e4"}, {"cp": 10, "line": "d2d4"}]}, board)
        cfg = RunConfig()
        buried = score_reply(board, "I like e2e4 here", lines, None, cfg, truncated=True)
        self.assertEqual(buried.status, "unparseable")
        self.assertEqual(buried.total, cfg.illegal_reward)
        exact = score_reply(board, "e2e4", lines, None, cfg)
        prose = score_reply(board, "I like e2e4 here", lines, None, cfg)
        self.assertTrue(exact.exact_format)
        self.assertFalse(prose.exact_format)
        self.assertAlmostEqual(exact.total - prose.total, cfg.format_bonus)

    def test_stockfish_capture_beats_a_quiet_move(self) -> None:
        path = _stockfish_path()
        if path is None:
            self.skipTest("stockfish is not installed")
        board = chess.Board("4k3/8/8/8/8/8/q7/R3K3 w Q - 0 1")
        engine = StockfishAnalyser(path, depth=4)
        try:
            root = engine.stm_wp(board)
            take = quality_from_analyser(board, "a1a2", engine, 0.02)
            quiet = quality_from_analyser(board, "e1d1", engine, 0.02)
        finally:
            engine.close()
        self.assertGreater(root, 0.5)
        self.assertGreater(take, 0.99)
        self.assertLess(quiet, 0.01)
        self.assertGreater(take, quiet)
