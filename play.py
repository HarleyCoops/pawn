"""Play Pawn (policy only, no search) against Stockfish at fixed UCI_Elo levels.

    uv run play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
"""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

from pawn.engine import Engine
from pawn.model import load
from pawn.stockfish import resolve_stockfish


def play_level(engine, level, games, movetime, open_plies, temp, seed, avoid_repetition, stockfish):
    rng = np.random.default_rng(seed)
    # A one-element list keeps paths that contain spaces intact.
    sfs = [chess.engine.SimpleEngine.popen_uci([stockfish]) for _ in range(games)]
    for sf in sfs:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
    boards = [chess.Board() for _ in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    limit = chess.engine.Limit(time=movetime)
    with ThreadPoolExecutor(16) as pool:
        while True:
            live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and b.ply() < 400]
            if not live:
                break
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if i not in set(mine)]
            opening = [i for i in mine if boards[i].ply() < open_plies]
            rest = [i for i in mine if boards[i].ply() >= open_plies]
            for group, t in ((opening, temp), (rest, 0.0)):
                picks = engine.best_moves([boards[i] for i in group], t, rng, avoid_repetition)
                for i, mv in zip(group, picks):
                    boards[i].push(mv)
            for i, res in zip(theirs, pool.map(lambda i: sfs[i].play(boards[i], limit), theirs)):
                boards[i].push(res.move)
    for sf in sfs:
        sf.quit()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
        else:
            l += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws, list(zip(boards, model_white))


def mle_elo(results):
    """Maximum-likelihood rating given (opponent_elo, score, games) triples."""
    best, best_ll = None, -1e18
    for r in range(600, 3400):
        ll = 0.0
        for opp, s, n in results:
            p = 1 / (1 + 10 ** ((opp - r) / 400))
            ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
        if ll > best_ll:
            best, best_ll = r, ll
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 1900, 2200])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8, help="plies sampled with temperature for variety")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action="store_true")
    ap.add_argument(
        "--stockfish",
        default=None,
        help="Stockfish executable (default: STOCKFISH_PATH, then PATH, then common install locations)",
    )
    args = ap.parse_args()

    stockfish = resolve_stockfish(args.stockfish)
    print(f"using Stockfish at {stockfish}", flush=True)
    engine = Engine(load(args.checkpoint))
    results = []
    for k, level in enumerate(args.levels):
        w, d, l, s, draws, _ = play_level(
            engine, level, args.games, args.movetime, args.open_plies, args.temp, k, args.avoid_repetition, stockfish
        )
        perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
        results.append((level, s, args.games))
    print(f"estimated Elo (Stockfish UCI_Elo scale): {mle_elo(results)}")


if __name__ == "__main__":
    main()
