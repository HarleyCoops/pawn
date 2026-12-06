"""Load Lichess-shaped eval JSONL and the DeepMind puzzle CSV.

The held-out split is a hash of the position (or the puzzle id), not "the
first N rows". Puzzle positions are removed from the Lichess stream the way
``prep.py`` removes them, so a puzzle square never shows up as a normal
training position.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import chess

from llm_rl.prompts import fen_key
from llm_rl.records import SplitName
from llm_rl.rewards import PVLine, choose_deepest_eval, lines_from_eval


@dataclass(frozen=True)
class LichessPosition:
    fen: str
    lines: tuple[PVLine, ...]
    split: SplitName

    def board(self) -> chess.Board:
        return chess.Board(self.fen)


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    fen: str
    moves: tuple[str, ...]
    rating: int
    split: SplitName

    def board_before_player(self) -> chess.Board:
        """Position the player must answer: the FEN after the opponent's first move."""
        board = chess.Board(self.fen)
        board.push_uci(self.moves[0])
        return board

    @property
    def player_move(self) -> str:
        return self.moves[1]


@dataclass(frozen=True)
class Example:
    """One prompt the trainer can score without looking at the other split."""

    fen: str
    lines: tuple[PVLine, ...]
    puzzle_target: str | None
    source: str
    split: SplitName
    puzzle_id: str | None = None
    rating: int | None = None

    def board(self) -> chess.Board:
        return chess.Board(self.fen)


@dataclass
class LoadReport:
    lichess_kept: int = 0
    lichess_skipped: int = 0
    lichess_puzzle_excluded: int = 0
    puzzles_kept: int = 0
    puzzles_skipped: int = 0


def split_name(key: str, eval_fraction: float, seed: int) -> SplitName:
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be between 0 and 1")
    digest = hashlib.sha256(f"{seed}\n{key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < eval_fraction:
        return "eval"
    return "train"


def puzzle_position_keys(puzzles: list[Puzzle]) -> set[str]:
    keys: set[str] = set()
    for puzzle in puzzles:
        board = chess.Board(puzzle.fen)
        keys.add(fen_key(board.fen()))
        for move in puzzle.moves:
            board.push_uci(move)
            keys.add(fen_key(board.fen()))
    return keys


def load_puzzles(path: str | Path, eval_fraction: float, seed: int) -> tuple[list[Puzzle], int]:
    puzzles: list[Puzzle] = []
    skipped = 0
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        missing = {"PuzzleId", "FEN", "Moves", "Rating"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            moves = tuple(str(row["Moves"]).split())
            if len(moves) < 2 or not str(row["FEN"]).strip():
                skipped += 1
                continue
            try:
                board = chess.Board(row["FEN"])
                board.push_uci(moves[0])
                chess.Move.from_uci(moves[1])
                rating = int(row["Rating"])
            except (ValueError, chess.InvalidMoveError):
                skipped += 1
                continue
            puzzle_id = str(row["PuzzleId"])
            puzzles.append(
                Puzzle(
                    puzzle_id=puzzle_id,
                    fen=row["FEN"].strip(),
                    moves=moves,
                    rating=rating,
                    split=split_name(puzzle_id, eval_fraction, seed),
                )
            )
    return puzzles, skipped


def load_lichess(
    path: str | Path,
    puzzle_keys: set[str],
    eval_fraction: float,
    seed: int,
    max_positions: int | None = None,
) -> tuple[list[LichessPosition], LoadReport]:
    kept: list[LichessPosition] = []
    report = LoadReport()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if max_positions is not None and len(kept) >= max_positions:
                break
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
                fen = str(record["fen"])
                board = chess.Board(fen)
            except (json.JSONDecodeError, KeyError, ValueError):
                report.lichess_skipped += 1
                continue
            key = fen_key(board.fen())
            if key in puzzle_keys:
                report.lichess_puzzle_excluded += 1
                continue
            deepest = choose_deepest_eval(record)
            if deepest is None:
                report.lichess_skipped += 1
                continue
            lines = lines_from_eval(deepest, board)
            if not lines:
                report.lichess_skipped += 1
                continue
            kept.append(
                LichessPosition(
                    fen=board.fen(),
                    lines=lines,
                    split=split_name(key, eval_fraction, seed),
                )
            )
            report.lichess_kept += 1
    return kept, report


def build_examples(
    lichess: list[LichessPosition],
    puzzles: list[Puzzle],
    puzzle_reward: bool,
) -> tuple[list[Example], list[Example], list[Puzzle]]:
    """Return train examples, held-out Lichess examples, and the puzzles used for scoring.

    Puzzle reward on: train on the puzzle train split, score the puzzle eval split.
    Puzzle reward off: do not train on puzzles, and score every loaded puzzle.
    Held-out Lichess positions are never returned in the train list.
    """
    train: list[Example] = []
    held_out: list[Example] = []
    for position in lichess:
        example = Example(
            fen=position.fen,
            lines=position.lines,
            puzzle_target=None,
            source="lichess",
            split=position.split,
        )
        if position.split == "train":
            train.append(example)
        elif position.split == "eval":
            held_out.append(example)
        else:
            raise RuntimeError(f"unexpected split {position.split!r}")
    if puzzle_reward:
        scored = [puzzle for puzzle in puzzles if puzzle.split == "eval"]
        for puzzle in puzzles:
            if puzzle.split != "train":
                continue
            board = puzzle.board_before_player()
            train.append(
                Example(
                    fen=board.fen(),
                    lines=(),
                    puzzle_target=puzzle.player_move,
                    source="puzzle",
                    split="train",
                    puzzle_id=puzzle.puzzle_id,
                    rating=puzzle.rating,
                )
            )
    else:
        scored = list(puzzles)
    return train, held_out, scored
