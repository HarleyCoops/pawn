"""Prep behavior that does not need the Lichess download or MLX."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import zstandard

import prep
from pawn.board import fen_key, uci_to_idx

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
CASTLE_FEN = "4k3/8/8/8/8/8/8/4K2R w K - 0 1"


def castle_line() -> str:
    body = {
        "fen": CASTLE_FEN,
        "evals": [{"depth": 12, "pvs": [{"cp": 80, "line": "e1h1"}, {"cp": 40, "line": "e1f1"}]}],
    }
    return json.dumps(body)


def write_puzzles(path: Path) -> None:
    path.write_text(
        "FEN,Moves\n"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1,e2e4\n",
        encoding="utf-8",
    )


def test_resolve_sizes_defaults():
    assert prep.resolve_sizes(False, None, None) == (prep.FULL_MAX, prep.FULL_SHARD)
    assert prep.resolve_sizes(True, None, None) == (prep.SMALL_MAX, prep.SMALL_SHARD)
    assert prep.resolve_sizes(True, 50_000, None) == (50_000, prep.SMALL_SHARD)
    assert prep.resolve_sizes(True, None, 10) == (prep.SMALL_MAX, 10)


def test_worker_count_never_below_one():
    assert prep.worker_count(1) == 1
    assert prep.worker_count(2) == 1
    assert prep.worker_count(8) == 6
    assert prep.worker_count(None, jobs=3) == 3


def test_parse_rewrites_king_takes_rook_castle_and_skips_junk(monkeypatch):
    monkeypatch.setattr(prep, "EXCLUDE", set())
    boards, _aux, pol_idx, pol_p, value = prep.parse(
        [
            "this is not json\n",
            json.dumps({"fen": CASTLE_FEN, "evals": []}),
            castle_line(),
        ]
    )
    assert len(value) == 1
    assert int(pol_idx[0, 0]) == uci_to_idx("e1g1", False)
    assert abs(float(pol_p[0].sum()) - 1.0) < 1e-3
    assert boards.shape == (1, 64)


def test_parse_drops_puzzle_positions(monkeypatch):
    monkeypatch.setattr(prep, "EXCLUDE", {fen_key(CASTLE_FEN)})
    boards, *_rest = prep.parse([castle_line()])
    assert len(boards) == 0


def test_missing_puzzles_exits(tmp_path: Path):
    proc = subprocess.run(
        [PYTHON, str(ROOT / "prep.py"), "--max", "10", "--puzzles", str(tmp_path / "missing.csv")],
        input="",
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "Puzzle file not found" in proc.stderr


def test_stdin_stops_at_max(tmp_path: Path):
    puzzles = tmp_path / "puzzles.csv"
    write_puzzles(puzzles)
    out = tmp_path / "out"
    lines = "\n".join(castle_line() for _ in range(25)) + "\n"
    proc = subprocess.run(
        [
            PYTHON,
            str(ROOT / "prep.py"),
            "--max",
            "10",
            "--no-val",
            "--chunk-lines",
            "5",
            "--jobs",
            "1",
            "--puzzles",
            str(puzzles),
            "--out",
            str(out),
        ],
        input=lines,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "done: 10 train positions" in proc.stdout
    assert "25 lines" not in proc.stdout
    shards = list(out.glob("train_*.npz"))
    assert len(shards) == 1
    assert not (out / "val.npz").exists()


def test_url_zst_holds_out_val_then_caps_train(tmp_path: Path):
    puzzles = tmp_path / "puzzles.csv"
    write_puzzles(puzzles)
    blob = zstandard.ZstdCompressor().compress(("\n".join(castle_line() for _ in range(40)) + "\n").encode())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    out = tmp_path / "out"
    try:
        proc = subprocess.run(
            [
                PYTHON,
                str(ROOT / "prep.py"),
                "--url",
                f"http://127.0.0.1:{port}/dump.jsonl.zst",
                "--max",
                "15",
                "--val",
                "5",
                "--chunk-lines",
                "5",
                "--jobs",
                "1",
                "--puzzles",
                str(puzzles),
                "--out",
                str(out),
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
    finally:
        server.shutdown()
    assert proc.returncode == 0, proc.stderr
    assert "wrote val.npz (5)" in proc.stdout
    assert "done: 15 train positions" in proc.stdout
    assert (out / "val.npz").is_file()
    assert list(out.glob("train_*.npz"))
