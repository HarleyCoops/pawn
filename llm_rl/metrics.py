"""Legal-move rate, best-move match, and DeepMind-style puzzle accuracy.

Pawn reports 74.6% on the 10,000-puzzle file and 53.9% best-move match on its
held-out Lichess positions. Those numbers are targets to put next to a score.
They are not a result of this package.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import chess

from llm_rl.data import Example, Puzzle
from llm_rl.prompts import canonical_legal_uci, parse_model_move
from llm_rl.rewards import best_ucis

PAWN_PUZZLE_ACCURACY = 0.746
PAWN_BEST_MOVE_MATCH = 0.539

Policy = Callable[[chess.Board], str | None]


def _rate(hits: int, total: int) -> float | None:
    if total == 0:
        return None
    return hits / total


def score_policy_on_examples(examples: Sequence[Example], policy: Policy) -> dict[str, float | int | None]:
    legal = 0
    best = 0
    best_total = 0
    for example in examples:
        board = example.board()
        text = policy(board)
        parsed = parse_model_move(board, text or "")
        if parsed.status == "legal":
            legal += 1
        if example.lines:
            best_total += 1
            tops = best_ucis(example.lines, board.fen())
            if parsed.status == "legal" and parsed.uci in tops:
                best += 1
    return {
        "n": len(examples),
        "legal_move_rate": _rate(legal, len(examples)),
        "legal_count": legal,
        "best_move_match": _rate(best, best_total),
        "best_move_count": best,
        "best_move_total": best_total,
        "pawn_best_move_reported": PAWN_BEST_MOVE_MATCH,
    }


def puzzle_solved(puzzle: Puzzle, policy: Policy) -> bool:
    """Same rule as pawn.engine.puzzle_accuracy and DeepMind's script.

    ``Moves[0]`` is the opponent's move. The policy plays every odd ply and
    must match the line, except that any checkmating move also counts.
    """
    board = chess.Board(puzzle.fen)
    for ply, solution in enumerate(puzzle.moves):
        if ply % 2 == 0:
            board.push_uci(solution)
            continue
        text = policy(board)
        parsed = parse_model_move(board, text or "")
        solution_uci = canonical_legal_uci(board, solution)
        if parsed.status != "legal" or parsed.uci is None:
            return False
        if solution_uci is not None and parsed.uci == solution_uci:
            board.push_uci(parsed.uci)
            continue
        board.push_uci(parsed.uci)
        return board.is_checkmate()
    return True


def puzzle_accuracy(puzzles: Sequence[Puzzle], policy: Policy) -> dict[str, float | int | None | dict]:
    if not puzzles:
        return {
            "n": 0,
            "accuracy": None,
            "solved": 0,
            "pawn_puzzle_reported": PAWN_PUZZLE_ACCURACY,
            "bands": {},
            "note": "no puzzles in this split",
        }
    solved_flags = [puzzle_solved(puzzle, policy) for puzzle in puzzles]
    bands: dict[str, dict[str, float | int]] = {}
    for lo in range(0, 3200, 400):
        chosen = [flag for puzzle, flag in zip(puzzles, solved_flags) if lo <= puzzle.rating < lo + 400]
        if not chosen:
            continue
        bands[f"{lo}-{lo + 399}"] = {
            "accuracy": sum(1 for flag in chosen if flag) / len(chosen),
            "n": len(chosen),
        }
    solved = sum(1 for flag in solved_flags if flag)
    return {
        "n": len(puzzles),
        "accuracy": solved / len(puzzles),
        "solved": solved,
        "pawn_puzzle_reported": PAWN_PUZZLE_ACCURACY,
        "bands": bands,
        "note": (
            "Pawn's 74.6% is the full 10,000-puzzle file. "
            "Compare it only when this score used that same file and no puzzle was used as a training reward."
        ),
    }
