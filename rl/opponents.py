"""Opponents and position scorers.

``RandomOpponent`` and ``MaterialScorer`` need no extra install. Stockfish is
the real opponent and the real dense reward. A limited-Elo engine plays the
moves. A second, unweakened engine at a shallow depth scores positions. One
engine cannot do both: ``UCI_LimitStrength`` also caps analysis, so the reward
would copy the opponent's blind spots.
"""

from __future__ import annotations

import math
import os
import random
import shutil
from dataclasses import dataclass

import chess
import chess.engine

from pawn.board import cp_to_wp

_CANDIDATES = (
    "/usr/games/stockfish",
    "/usr/bin/stockfish",
    "/usr/local/bin/stockfish",
    "/opt/homebrew/bin/stockfish",
)

_PIECE_VALUE = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
}


def find_stockfish(path: str | None = None) -> str:
    if path:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        raise FileNotFoundError(f"stockfish not found at {path}")
    found = shutil.which("stockfish")
    if found:
        return found
    for candidate in _CANDIDATES:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(
        "stockfish was not found. Install it (`apt install stockfish` or "
        "`brew install stockfish`) or pass --stockfish-path. "
        "Until then, use --opponent random and, for a dense reward, --scorer material."
    )


def score_to_phi(score: chess.engine.Score) -> float:
    """Map a python-chess ``Score`` (from one side's point of view) to [-1, 1]."""
    cp = score.score(mate_score=10_000)
    if cp is None:
        return 0.0
    return 2.0 * cp_to_wp(float(cp)) - 1.0


class RandomOpponent:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def choose(self, board: chess.Board) -> chess.Move:
        return self.rng.choice(list(board.legal_moves))

    def close(self) -> None:
        return None


class MaterialScorer:
    """Toy potential in [-1, 1] from piece counts. For tests and for trying the
    loop before Stockfish is installed. It is not one of the two real rewards.
    """

    def phi(self, board: chess.Board, color: chess.Color) -> float:
        if board.is_checkmate():
            return -1.0 if board.turn == color else 1.0
        if board.is_game_over(claim_draw=True):
            return 0.0
        score = 0.0
        for piece, value in _PIECE_VALUE.items():
            score += value * len(board.pieces(piece, color))
            score -= value * len(board.pieces(piece, not color))
        return math.tanh(score / 8.0)

    def close(self) -> None:
        return None


class Stockfish:
    """One Stockfish process. Use a limited-Elo instance to play, and a separate
    unlimited instance to evaluate.
    """

    def __init__(
        self,
        path: str,
        *,
        elo: int | None = None,
        skill: int | None = None,
        movetime: float | None = 0.05,
        depth: int | None = None,
        eval_depth: int = 4,
        threads: int = 1,
        hash_mb: int = 16,
    ):
        self.eval_depth = eval_depth
        self._engine = chess.engine.SimpleEngine.popen_uci(path)
        options: dict[str, int | bool] = {"Threads": threads, "Hash": hash_mb}
        if elo is not None and skill is not None:
            raise ValueError("pass Stockfish elo or skill, not both")
        if elo is not None:
            elo_option = self._engine.options.get("UCI_Elo")
            if elo_option is None or elo_option.min is None or elo_option.max is None:
                self._engine.quit()
                raise RuntimeError("this Stockfish build has no UCI_Elo option")
            if elo < elo_option.min or elo > elo_option.max:
                self._engine.quit()
                raise ValueError(
                    f"UCI_Elo {elo} is outside {elo_option.min}..{elo_option.max} for {path}"
                )
            options["UCI_LimitStrength"] = True
            options["UCI_Elo"] = elo
        if skill is not None:
            options["Skill Level"] = skill
        try:
            self._engine.configure(options)
        except Exception:
            self._engine.quit()
            raise
        if movetime is not None:
            self._play_limit = chess.engine.Limit(time=movetime)
        else:
            self._play_limit = chess.engine.Limit(depth=depth or 1)

    def choose(self, board: chess.Board) -> chess.Move:
        played = self._engine.play(board, self._play_limit)
        if played.move is None:
            raise RuntimeError(f"stockfish returned no move in {board.fen()}")
        return played.move

    def phi(self, board: chess.Board, color: chess.Color) -> float:
        if board.is_checkmate():
            return -1.0 if board.turn == color else 1.0
        if board.is_game_over(claim_draw=True):
            return 0.0
        info = self._engine.analyse(board, chess.engine.Limit(depth=self.eval_depth))
        return score_to_phi(info["score"].pov(color))

    def close(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None


@dataclass
class Resources:
    player: RandomOpponent | Stockfish | None
    scorer: MaterialScorer | Stockfish | None

    def close(self) -> None:
        if self.player is not None:
            self.player.close()
        if self.scorer is not None and self.scorer is not self.player:
            self.scorer.close()


def open_resources(
    *,
    opponent: str,
    scorer: str,
    stockfish_path: str | None,
    elo: int | None,
    skill: int | None,
    movetime: float | None,
    depth: int | None,
    eval_depth: int,
    seed: int,
) -> Resources:
    player: RandomOpponent | Stockfish | None
    if opponent == "selfplay":
        player = None
    elif opponent == "random":
        player = RandomOpponent(seed)
    elif opponent == "stockfish":
        player = Stockfish(
            find_stockfish(stockfish_path),
            elo=None if skill is not None else elo,
            skill=skill,
            movetime=movetime,
            depth=depth,
            eval_depth=eval_depth,
        )
    else:
        raise AssertionError(f"unhandled opponent: {opponent!r}")

    scorer_impl: MaterialScorer | Stockfish | None
    if scorer == "none":
        scorer_impl = None
    elif scorer == "material":
        scorer_impl = MaterialScorer()
    elif scorer == "stockfish":
        scorer_impl = Stockfish(
            find_stockfish(stockfish_path),
            elo=None,
            skill=None,
            movetime=None,
            depth=eval_depth,
            eval_depth=eval_depth,
        )
    else:
        raise AssertionError(f"unhandled scorer: {scorer!r}")
    return Resources(player, scorer_impl)
