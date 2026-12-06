import chess

from rl.eval import mle_elo, puzzle_accuracy


PUZZLE_FEN = "6k1/8/6K1/5Q2/8/8/8/8 b - - 0 1"
SOLUTION = "g8h8 f5f8"
OTHER_MATE = "f5c8"


class _Scripted:
    def __init__(self, uci: str):
        self.uci = uci

    def best_moves(self, boards):
        return [chess.Move.from_uci(self.uci) for _ in boards]


def _write(path, moves_tail: str) -> None:
    path.write_text(
        "PuzzleId,FEN,Moves,Rating\n"
        f"m1,{PUZZLE_FEN},{moves_tail},450\n",
        encoding="utf-8",
    )


def test_exact_solution_and_any_mate_both_count():
    board = chess.Board(PUZZLE_FEN)
    board.push_uci("g8h8")
    board.push_uci(OTHER_MATE)
    assert board.is_checkmate()

    from pathlib import Path

    path = Path("/tmp/pawn-rl-puzzles.csv")
    _write(path, SOLUTION)
    solved = puzzle_accuracy(_Scripted("f5f8"), str(path))
    assert solved["accuracy"] == 1.0
    assert solved["n"] == 1
    assert solved["bands"]["400-799"]["n"] == 1

    other = puzzle_accuracy(_Scripted(OTHER_MATE), str(path))
    assert other["accuracy"] == 1.0

    missed = puzzle_accuracy(_Scripted("f5f7"), str(path))
    assert missed["accuracy"] == 0.0


def test_mle_elo_of_an_even_score_is_the_opponent():
    assert mle_elo([(1600, 0.5, 200)]) == 1600
