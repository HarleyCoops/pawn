"""Rewards for one reply.

Illegal and unreadable replies get a flat penalty. A legal move scores the
gap between its side-to-move win probability and the best line we know, using
the same centipawn curve and the same 0.02 temperature pawn uses for its soft
targets. A puzzle can add a second point for the solution move (or any mate).

Lichess eval ``cp`` and ``mate`` are from White's point of view. ``prep.py``
flips them when Black is to move. This file does the same.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import chess
import chess.engine

from llm_rl.config import RunConfig
from llm_rl.prompts import canonical_legal_uci, parse_model_move
from llm_rl.records import RewardParts

# Lichess centipawn -> win probability. Same constant as pawn.board.cp_to_wp.
_CP_SCALE = 0.00368208


def cp_to_wp(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-_CP_SCALE * cp))


def white_wp_from_pv(pv: dict) -> float | None:
    mate = pv.get("mate")
    if mate is not None:
        return 1.0 if int(mate) > 0 else 0.0
    if "cp" not in pv or pv["cp"] is None:
        return None
    return cp_to_wp(float(pv["cp"]))


@dataclass(frozen=True)
class PVLine:
    uci: str
    white_wp: float


def stm_wp(white_wp: float, fen: str) -> float:
    side = fen.split()[1]
    if side == "w":
        return white_wp
    if side == "b":
        return 1.0 - white_wp
    raise ValueError(f"FEN side to move must be w or b, got {side!r}")


def quality_from_gap(played_wp: float | None, best_wp: float, tau: float) -> float:
    """1 for the best line. About 1/e when the move is ``tau`` worse. 0 if we have no score."""
    if played_wp is None:
        return 0.0
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    return min(1.0, math.exp((played_wp - best_wp) / tau))


def lines_from_eval(eval_obj: dict, board: chess.Board) -> tuple[PVLine, ...]:
    found: dict[str, float] = {}
    for pv in eval_obj.get("pvs") or []:
        line = pv.get("line") or ""
        parts = str(line).split()
        if not parts:
            continue
        white = white_wp_from_pv(pv)
        if white is None:
            continue
        uci = canonical_legal_uci(board, parts[0])
        if uci is None:
            continue
        previous = found.get(uci)
        if previous is None or stm_wp(white, board.fen()) > stm_wp(previous, board.fen()):
            found[uci] = white
    ordered = [PVLine(uci, wp) for uci, wp in found.items()]
    fen = board.fen()
    ordered.sort(key=lambda item: stm_wp(item.white_wp, fen), reverse=True)
    return tuple(ordered)


def best_ucis(lines: tuple[PVLine, ...], fen: str) -> set[str]:
    if not lines:
        return set()
    scored = {line.uci: stm_wp(line.white_wp, fen) for line in lines}
    best = max(scored.values())
    return {uci for uci, wp in scored.items() if abs(wp - best) <= 1e-9}


def choose_deepest_eval(record: dict) -> dict | None:
    evals = record.get("evals") or []
    if not evals:
        return None
    return max(evals, key=lambda item: (item.get("depth") or 0, len(item.get("pvs") or [])))


def quality_from_lines(uci: str, lines: tuple[PVLine, ...], fen: str, tau: float) -> tuple[float, bool]:
    if not lines:
        return 0.0, False
    scored = {line.uci: stm_wp(line.white_wp, fen) for line in lines}
    best = max(scored.values())
    played = scored.get(uci)
    return quality_from_gap(played, best, tau), uci in best_ucis(lines, fen)


class StockfishAnalyser:
    """Live engine scores. Not used unless ``use_stockfish`` is on and the binary exists."""

    def __init__(self, path: str, depth: int) -> None:
        self.depth = depth
        self.engine = chess.engine.SimpleEngine.popen_uci(path)

    def stm_wp(self, board: chess.Board) -> float:
        info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        pov = info["score"].pov(board.turn)
        if pov.is_mate():
            mate = pov.mate()
            if mate is None:
                raise RuntimeError("Stockfish returned a mate score without a distance")
            return 1.0 if mate > 0 else 0.0
        cp = pov.score(mate_score=100_000)
        if cp is None:
            raise RuntimeError("Stockfish returned a score without centipawns")
        return cp_to_wp(cp)

    def close(self) -> None:
        self.engine.quit()


def quality_from_analyser(board: chess.Board, uci: str, analyser: StockfishAnalyser, tau: float) -> float:
    """Compare the played move with the engine's view of the position before the move.

    The search before the move is the value of the best move. After the move we
    search again and flip the score, because the engine now speaks for the opponent.
    """
    best = analyser.stm_wp(board)
    after = board.copy(stack=False)
    after.push_uci(uci)
    played = 1.0 - analyser.stm_wp(after)
    return quality_from_gap(played, best, tau)


def puzzle_hit(board: chess.Board, uci: str, target_uci: str) -> float:
    """1 if the move is the solution, or if it mates (Lichess counts any mate)."""
    move = chess.Move.from_uci(uci)
    if move not in board.legal_moves:
        return 0.0
    target = canonical_legal_uci(board, target_uci)
    if target is not None and uci == target:
        return 1.0
    trial = board.copy(stack=False)
    trial.push(move)
    if trial.is_checkmate():
        return 1.0
    return 0.0


def score_reply(
    board: chess.Board,
    text: str,
    lines: tuple[PVLine, ...],
    puzzle_target: str | None,
    cfg: RunConfig,
    analyser: StockfishAnalyser | None = None,
    truncated: bool = False,
) -> RewardParts:
    # A cut-off thought can contain a move-shaped token before the answer.
    # Counting that as a success teaches the model to think longer, which is
    # what pushed every sample into the token cap on the free-tier smoke.
    if truncated:
        return RewardParts(
            total=cfg.illegal_reward,
            status="unparseable",
            uci=None,
            quality=None,
            puzzle_hit=None,
            best_move=False if lines else None,
            exact_format=False,
        )
    parsed = parse_model_move(board, text)
    if parsed.status != "legal" or parsed.uci is None:
        return RewardParts(
            total=cfg.illegal_reward,
            status=parsed.status,
            uci=parsed.uci,
            quality=None,
            puzzle_hit=None,
            best_move=False if lines else None,
        )
    quality, is_best = quality_from_lines(parsed.uci, lines, board.fen(), cfg.quality_tau)
    if not lines and cfg.use_stockfish and analyser is not None:
        quality = quality_from_analyser(board, parsed.uci, analyser, cfg.quality_tau)
        is_best = None
    total = cfg.quality_weight * quality
    hit: float | None = None
    if puzzle_target is not None and cfg.puzzle_reward:
        hit = puzzle_hit(board, parsed.uci, puzzle_target)
        total += cfg.puzzle_weight * hit
    exact = text.strip().lower() == parsed.uci
    if exact:
        total += cfg.format_bonus
    return RewardParts(
        total=total,
        status="legal",
        uci=parsed.uci,
        quality=quality,
        puzzle_hit=hit,
        best_move=is_best,
        exact_format=exact,
    )
