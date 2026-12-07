"""Build real train / validation / test sets and label them with Stockfish.

Sources (streamed heads, not full downloads):
- Lichess puzzle database: https://database.lichess.org/lichess_db_puzzle.csv.zst
- Lichess evaluation database: https://database.lichess.org/lichess_db_eval.jsonl.zst
  (positions only; the stored evals are ignored and every position is relabeled)

Every position gets one Stockfish search with MultiPV equal to the number of
legal moves at a fixed depth, single thread. That gives a score for every
legal move, from the side to move's point of view, so the RL reward and the
centipawn loss are table lookups instead of live engine calls.

Puzzle rows: the FEN is the position before the opponent's move. The first
move in ``Moves`` is the opponent's. The position the solver faces is the FEN
after that move, and the solution is ``Moves[1:]``.

Splits are disjoint by position and by source game. Validation picks the
checkpoint. Test is only used for the baseline and the final numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine

from llm_rl.prompts import fen_key

RATING_BINS: tuple[tuple[int, int], ...] = (
    (0, 1000),
    (1000, 1400),
    (1400, 1800),
    (1800, 2200),
    (2200, 2600),
    (2600, 10_000),
)
MATE_SCORE = 100_000


def rating_bin(rating: int) -> int:
    for index, (low, high) in enumerate(RATING_BINS):
        if low <= rating < high:
            return index
    raise ValueError(f"rating {rating} outside the bins")


def puzzle_record(row: dict) -> dict | None:
    """Turn one CSV row into the solver's position, or None if it is unusable."""
    moves = row["Moves"].split()
    if len(moves) < 2:
        return None
    board = chess.Board(row["FEN"])
    try:
        first = chess.Move.from_uci(moves[0])
    except ValueError:
        return None
    if first not in board.legal_moves:
        return None
    board.push(first)
    check = board.copy(stack=False)
    for uci in moves[1:]:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return None
        if move not in check.legal_moves:
            return None
        check.push(move)
    game = row.get("GameUrl", "").split("/game/")[-1].split("/")[0].split("#")[0]
    return {
        "fen": board.fen(),
        "source": "lichess_puzzle",
        "puzzle_id": row["PuzzleId"],
        "rating": int(row["Rating"]),
        "rating_bin": rating_bin(int(row["Rating"])),
        "themes": row.get("Themes", ""),
        "game_id": game,
        "solution": moves[1:],
    }


def load_puzzles(path: Path, max_rd: int, min_plays: int) -> list[dict]:
    out: list[dict] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["RatingDeviation"]) > max_rd or int(row["NbPlays"]) < min_plays:
                continue
            record = puzzle_record(row)
            if record is not None:
                out.append(record)
    return out


def load_eval_positions(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open() as handle:
        for line in handle:
            obj = json.loads(line)
            fen = obj["fen"] + " 0 1"
            board = chess.Board(fen)
            if board.is_game_over() or board.legal_moves.count() < 2:
                continue
            out.append({"fen": board.fen(), "source": "lichess_eval_position"})
    return out


def split_puzzles(
    puzzles: list[dict],
    per_bin: dict[str, int],
    seed: int,
) -> dict[str, list[dict]]:
    """Stratified by rating bin. No two splits share a game or a position."""
    rng = random.Random(seed)
    by_bin: dict[int, list[dict]] = {index: [] for index in range(len(RATING_BINS))}
    for record in puzzles:
        by_bin[record["rating_bin"]].append(record)
    splits: dict[str, list[dict]] = {name: [] for name in per_bin}
    used_games: set[str] = set()
    used_keys: set[str] = set()
    order = ["test", "val", "train"]
    for index in range(len(RATING_BINS)):
        pool = by_bin[index]
        rng.shuffle(pool)
        cursor = 0
        for name in order:
            if name not in per_bin:
                continue
            want = per_bin[name]
            taken = 0
            while taken < want and cursor < len(pool):
                record = pool[cursor]
                cursor += 1
                key = fen_key(record["fen"])
                if record["game_id"] in used_games or key in used_keys:
                    continue
                used_games.add(record["game_id"])
                used_keys.add(key)
                splits[name].append(record)
                taken += 1
    return splits


# ---- Stockfish labeling -------------------------------------------------

_ENGINE: chess.engine.SimpleEngine | None = None
_DEPTH = 12


def _init_worker(path: str, depth: int) -> None:
    global _ENGINE, _DEPTH
    _ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    _ENGINE.configure({"Threads": 1, "Hash": 64})
    _DEPTH = depth


def score_all_moves(engine: chess.engine.SimpleEngine, board: chess.Board, depth: int) -> dict[str, int]:
    """Centipawns for every legal move, side-to-move point of view. Mate is +/-(100000 - plies)."""
    n = board.legal_moves.count()
    infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=n)
    if isinstance(infos, dict):
        infos = [infos]
    table: dict[str, int] = {}
    for info in infos:
        pv = info.get("pv")
        if not pv:
            continue
        score = info["score"].pov(board.turn).score(mate_score=MATE_SCORE)
        if score is None:
            continue
        table[pv[0].uci()] = int(score)
    missing = [move for move in board.legal_moves if move.uci() not in table]
    for move in missing:
        after = board.copy(stack=False)
        after.push(move)
        if after.is_game_over():
            outcome = after.outcome()
            table[move.uci()] = MATE_SCORE if outcome and outcome.winner == board.turn else 0
            continue
        info = engine.analyse(after, chess.engine.Limit(depth=max(1, depth - 1)))
        score = info["score"].pov(board.turn).score(mate_score=MATE_SCORE)
        table[move.uci()] = int(score or 0)
    return table


def _label(record: dict) -> dict:
    assert _ENGINE is not None
    board = chess.Board(record["fen"])
    table = score_all_moves(_ENGINE, board, _DEPTH)
    best_cp = max(table.values())
    best = sorted(uci for uci, cp in table.items() if cp == best_cp)
    out = dict(record)
    out["sf_depth"] = _DEPTH
    out["sf_cp"] = table
    out["sf_best"] = best
    return out


def label_file(records: list[dict], out_path: Path, engine_path: str, depth: int, workers: int) -> None:
    done: set[str] = set()
    if out_path.exists():
        with out_path.open() as handle:
            for line in handle:
                done.add(json.loads(line)["fen"])
    todo = [record for record in records if record["fen"] not in done]
    print(f"{out_path.name}: {len(done)} already labeled, {len(todo)} to go", flush=True)
    if not todo:
        return
    start = time.time()
    with mp.Pool(workers, initializer=_init_worker, initargs=(engine_path, depth)) as pool, out_path.open("a") as out:
        for count, labeled in enumerate(pool.imap_unordered(_label, todo, chunksize=4), start=1):
            out.write(json.dumps(labeled) + "\n")
            if count % 250 == 0:
                out.flush()
                rate = count / (time.time() - start)
                print(f"  {out_path.name}: {count}/{len(todo)} ({rate:.1f}/s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_rl.realdata")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--stockfish", default=os.path.expanduser("~/.local/bin/stockfish"))
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--test-per-bin", type=int, default=100)
    parser.add_argument("--val-per-bin", type=int, default=50)
    parser.add_argument("--train-puzzles-per-bin", type=int, default=1000)
    parser.add_argument("--train-eval-positions", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args(argv)
    data = Path(args.data_dir)
    puzzles = load_puzzles(data / "puzzles_head.csv", max_rd=100, min_plays=50)
    splits = split_puzzles(
        puzzles,
        {"test": args.test_per_bin, "val": args.val_per_bin, "train": args.train_puzzles_per_bin},
        args.seed,
    )
    held_keys = {fen_key(r["fen"]) for name in ("test", "val") for r in splits[name]}
    train_keys = {fen_key(r["fen"]) for r in splits["train"]}
    rng = random.Random(args.seed + 1)
    positions = load_eval_positions(data / "evals_head.jsonl")
    rng.shuffle(positions)
    extra: list[dict] = []
    for record in positions:
        key = fen_key(record["fen"])
        if key in held_keys or key in train_keys:
            continue
        train_keys.add(key)
        extra.append(record)
        if len(extra) >= args.train_eval_positions:
            break
    train = splits["train"] + extra
    rng.shuffle(train)
    print(
        f"test={len(splits['test'])} val={len(splits['val'])} "
        f"train={len(train)} (puzzles {len(splits['train'])}, eval positions {len(extra)})",
        flush=True,
    )
    for name, records in (("test", splits["test"]), ("val", splits["val"]), ("train", train)):
        label_file(records, data / f"{name}.jsonl", args.stockfish, args.depth, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
