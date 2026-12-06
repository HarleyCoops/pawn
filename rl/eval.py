"""Puzzle accuracy and Elo versus limited-strength Stockfish.

The puzzle rule matches ``pawn.engine.puzzle_accuracy``: in the Moves column,
ply 0 is the opponent's move, the policy plays every odd ply, and the line
must match exactly unless the policy's move is checkmate. Bands are the same
400-point buckets.

Elo matches ``play.mle_elo`` and ``play.play_level``: fixed ``UCI_Elo``, one
thread, 16 MB hash, colors alternate, and a truncated game counts as a draw
in the score. This hook does not apply play.py's repetition filter. Games are
played one at a time; ``play.py`` runs many games at once.
"""

from __future__ import annotations

import csv
import math

import chess

from rl.env import ChessEnv
from rl.opponents import Stockfish, find_stockfish
from rl.policy import best_moves, select_moves


def puzzle_accuracy(policy, path: str = "data/puzzles.csv", limit: int | None = None) -> dict:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"no puzzles in {path}")
    for column in ("FEN", "Moves", "Rating"):
        if column not in rows[0]:
            raise ValueError(f"{path} is missing a {column} column")
    boards = [chess.Board(row["FEN"]) for row in rows]
    moves = [row["Moves"].split() for row in rows]
    solved: list[bool | None] = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i, flag in enumerate(solved) if flag is None]
        if not active:
            break
        need: list[int] = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if need:
            chosen = _choose(policy, [boards[i] for i in need])
            for i, move in zip(need, chosen):
                if move.uci() != moves[i][ply]:
                    boards[i].push(move)
                    solved[i] = boards[i].is_checkmate()
                else:
                    boards[i].push(move)
        ply += 1
        if ply > 80:
            for i in active:
                if solved[i] is None:
                    solved[i] = False
            break
    flags = [bool(flag) for flag in solved]
    ratings = [int(row["Rating"]) for row in rows]
    bands: dict[str, dict[str, float | int]] = {}
    for lo in range(0, 3200, 400):
        members = [flag for flag, rating in zip(flags, ratings) if lo <= rating < lo + 400]
        if members:
            bands[f"{lo}-{lo + 399}"] = {
                "accuracy": sum(members) / len(members),
                "n": len(members),
            }
    return {"accuracy": sum(flags) / len(flags), "n": len(flags), "bands": bands}


def mle_elo(results: list[tuple[int, float, int]]) -> int:
    """Maximum-likelihood rating. Same scan as ``play.mle_elo``.

    Each triple is (opponent_elo, score in [0, 1], games).
    """
    best, best_ll = 1500, -1e18
    for rating in range(600, 3400):
        ll = 0.0
        for opp, score, n in results:
            p = 1 / (1 + 10 ** ((opp - rating) / 400))
            ll += n * (score * math.log(p) + (1 - score) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = rating, ll
    return best


def elo_vs_stockfish(
    policy,
    *,
    levels: list[int],
    games: int,
    movetime: float | None = 0.05,
    max_plies: int = 160,
    stockfish_path: str | None = None,
    skill: int | None = None,
    open_plies: int = 0,
    temperature: float = 0.0,
    eval_depth: int = 4,
) -> dict:
    """Greedy (optional warm-up samples) games at each limited Elo.

    Truncations count as draws in the score, and are also reported on their own.
    """
    if games < 1:
        raise ValueError("games must be positive")
    path = find_stockfish(stockfish_path)
    level_rows = []
    triples: list[tuple[int, float, int]] = []
    for level in levels:
        row = _play_level(
            policy,
            path=path,
            level=level,
            games=games,
            movetime=movetime,
            max_plies=max_plies,
            skill=skill,
            open_plies=open_plies,
            temperature=temperature,
            eval_depth=eval_depth,
        )
        level_rows.append(row)
        triples.append((level, row["score"], games))
    return {"levels": level_rows, "estimated_elo": mle_elo(triples)}


def _play_level(
    policy,
    *,
    path: str,
    level: int,
    games: int,
    movetime: float | None,
    max_plies: int,
    skill: int | None,
    open_plies: int,
    temperature: float,
    eval_depth: int,
) -> dict:
    engine = Stockfish(
        path,
        elo=None if skill is not None else level,
        skill=skill,
        movetime=movetime,
        eval_depth=eval_depth,
    )
    wins = draws = losses = truncated = 0
    try:
        for game in range(games):
            color = chess.WHITE if game % 2 == 0 else chess.BLACK
            env = ChessEnv(
                mode="stockfish",
                reward_mode="outcome",
                opponent=engine,
                max_plies=max_plies,
                agent_color=color,
            )
            result_name, was_truncated = _play_eval_game(
                policy, env, open_plies=open_plies, temperature=temperature
            )
            if was_truncated or result_name == "draw":
                draws += 1
            elif result_name == "win":
                wins += 1
            elif result_name == "loss":
                losses += 1
            else:
                raise AssertionError(f"unhandled result {result_name!r}")
            if was_truncated:
                truncated += 1
    finally:
        engine.close()
    score = (wins + 0.5 * draws) / games
    perf = level + 400 * math.log10(max(score, 1e-3) / max(1 - score, 1e-3))
    return {
        "elo": level,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "truncated": truncated,
        "score": score,
        "perf": perf,
    }


def _play_eval_game(policy, env: ChessEnv, *, open_plies: int, temperature: float) -> tuple[str, bool]:
    board = env.reset()
    agent_moves = 0
    while True:
        greedy = agent_moves >= open_plies or temperature == 0
        action = select_moves(
            policy,
            [board],
            temperature=temperature,
            deterministic=greedy,
        )[0]
        result = env.step(action.move)
        agent_moves += 1
        if result.terminated or result.truncated:
            return str(result.info["result"]), bool(result.truncated)
        board = result.board


def _choose(policy, boards: list[chess.Board]) -> list[chess.Move]:
    choose = getattr(policy, "best_moves", None)
    if callable(choose):
        return list(choose(boards))
    return best_moves(policy, boards)
