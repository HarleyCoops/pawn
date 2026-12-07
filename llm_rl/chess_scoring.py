"""Scores for one reply against a full Stockfish move table.

``sf_cp`` maps every legal UCI move to centipawns from the side to move's
point of view (mate is +/-100000 minus plies). All numbers here come from that
table. Nothing is estimated.

- Centipawn loss uses scores clamped to +/-1000, the convention Lichess uses
  for average centipawn loss, so a missed mate counts as at most 1000 cp lost
  instead of a 100000 cp outlier.
- The RL reward uses win probability (Lichess curve), which is bounded and
  does not punish moves in already-decided positions as hard as raw cp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import chess

from llm_rl.prompts import parse_model_move

CP_CLAMP = 1000
_WP_SCALE = 0.00368208


def clamp_cp(cp: int | float) -> float:
    return float(max(-CP_CLAMP, min(CP_CLAMP, cp)))


def win_prob(cp: int | float) -> float:
    return 1.0 / (1.0 + math.exp(-_WP_SCALE * clamp_cp(cp)))


def centipawn_loss(sf_cp: dict[str, int], uci: str) -> float:
    best = clamp_cp(max(sf_cp.values()))
    return max(0.0, best - clamp_cp(sf_cp[uci]))


def is_best(sf_cp: dict[str, int], uci: str) -> bool:
    return sf_cp[uci] == max(sf_cp.values())


@dataclass(frozen=True)
class RewardSpec:
    illegal: float = -1.5
    best_bonus: float = 0.5
    format_bonus: float = 0.1


@dataclass(frozen=True)
class Scored:
    reward: float
    status: str  # legal | illegal | unparseable | truncated
    uci: str | None
    best: bool
    cpl: float | None
    exact_format: bool


def score(board: chess.Board, text: str, truncated: bool, sf_cp: dict[str, int], spec: RewardSpec) -> Scored:
    """Reward for a legal move: 1 - 2 * (win-prob lost vs the best move), so -1..1, plus bonuses."""
    if truncated:
        return Scored(spec.illegal, "truncated", None, False, None, False)
    parsed = parse_model_move(board, text)
    if parsed.status != "legal" or parsed.uci is None or parsed.uci not in sf_cp:
        return Scored(spec.illegal, parsed.status if parsed.status != "legal" else "illegal", parsed.uci, False, None, False)
    uci = parsed.uci
    best_wp = win_prob(max(sf_cp.values()))
    gap = max(0.0, best_wp - win_prob(sf_cp[uci]))
    top = is_best(sf_cp, uci)
    exact = text.strip().lower() == uci
    reward = 1.0 - 2.0 * gap + (spec.best_bonus if top else 0.0) + (spec.format_bonus if exact else 0.0)
    return Scored(reward, "legal", uci, top, centipawn_loss(sf_cp, uci), exact)


def puzzle_move_ok(board: chess.Board, uci: str, expected: str, last_solver_move: bool) -> bool:
    """Lichess rule: the solution move, or any move that mates."""
    if uci == expected:
        return True
    move = chess.Move.from_uci(uci)
    trial = board.copy(stack=False)
    trial.push(move)
    return trial.is_checkmate()
