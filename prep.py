"""Stream the Lichess evaluation dump and write training shards.

The dump is one JSON object per line, compressed with zstd. Two ways to read it:

    curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | uv run prep.py

    uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst

--max is how many training positions to keep. The default is 180000000, which is
the full run. --small is the preset for the first 1000000 training positions.
The first --val positions (default 100000) are written to val.npz and do not
count toward --max, matching the original split.
"""

import argparse
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from multiprocessing import Pool, freeze_support

import chess
import numpy as np

from pawn.board import encode_fen, fen_key, pv_wp_white, uci_to_idx

try:
    import zstandard
except ImportError:  # the stdin | zstd pipe still works without this package
    zstandard = None

K = 5
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
POLICY_TAU = 0.02  # win-probability gap that costs a factor of e in target mass
EXCLUDE: set = set()

FULL_MAX = 180_000_000
FULL_SHARD = 2_000_000
SMALL_MAX = 1_000_000
SMALL_SHARD = 250_000
CHUNK_LINES = 20_000
PUZZLES_URL = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
EVALS_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
_USER_AGENT = "pawn-prep/0.1 (+https://github.com/HarleyCoops/pawn)"


def resolve_sizes(small: bool, maximum: int | None, shard: int | None) -> tuple[int, int]:
    """Pick the training-position cap and shard size.

    An explicit --max or --shard always wins. --small only fills in the ones
    you left unset, so `--small --max 50000` keeps 50,000 positions.
    """
    if maximum is None:
        maximum = SMALL_MAX if small else FULL_MAX
    if shard is None:
        shard = SMALL_SHARD if small else FULL_SHARD
    if maximum < 1:
        raise SystemExit("--max must be >= 1")
    if shard < 1:
        raise SystemExit("--shard must be >= 1")
    return maximum, shard


def worker_count(cpus: int | None = None, jobs: int | None = None) -> int:
    """How many parser processes to start.

    The historical default is two fewer than the machine's CPUs, so the
    feeder and the OS still have room. One or two CPUs used to pass 0 or a
    negative number into Pool and crash. Always return at least 1.
    """
    if jobs is not None:
        if jobs < 1:
            raise SystemExit("--jobs must be >= 1")
        return jobs
    n = cpus if cpus is not None else (os.cpu_count() or 1)
    return max(1, n - 2)


def puzzle_keys(path: str) -> set:
    if not os.path.isfile(path):
        raise SystemExit(
            f"Puzzle file not found: {path}\n"
            "Prep drops every puzzle position from the training data.\n"
            "Download the file first. In PowerShell, curl is an alias, so use curl.exe:\n"
            f"  curl -L -o data/puzzles.csv {PUZZLES_URL}"
        )
    keys = set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def parse(lines):
    n = len(lines)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    pol_idx = np.full((n, K), 65535, np.uint16)
    pol_p = np.zeros((n, K), np.float16)
    value = np.zeros(n, np.float16)
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d["fen"]
        if fen_key(fen) in EXCLUDE or not d["evals"]:
            continue
        ev = max(d["evals"], key=lambda e: (e["depth"], len(e["pvs"])))
        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        for pv in ev["pvs"][:K]:
            if not pv.get("line"):
                continue
            wp = pv_wp_white(pv)
            mv = pv["line"].split()[0]
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))
        if not moves:
            continue
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        boards[j] = b
        aux[j] = (c, e)
        for k, (m, x) in enumerate(zip(moves, w)):
            pol_idx[j, k] = m
            pol_p[j, k] = x / s
        value[j] = wps[0]
        j += 1
    return boards[:j], aux[:j], pol_idx[:j], pol_p[:j], value[:j]


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


class CountingStream:
    """Count lines as the parser pulls them, so a small run can stop early."""

    def __init__(self, stream):
        self.stream = stream
        self.n = 0

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self.stream)
        self.n += 1
        return line


def save(out, name, parts, keep: int | None = None):
    cat = [np.concatenate(x) for x in zip(*parts)]
    # Trim only the final training shard, so --max is exact and the file is
    # still a prefix of the dump. Earlier shards are written whole, which
    # keeps the next shard contiguous instead of leaving a hole.
    if keep is not None:
        cat = [array[:keep] for array in cat]
    np.savez(os.path.join(out, name), boards=cat[0], aux=cat[1], pol_idx=cat[2], pol_p=cat[3], value=cat[4])


def _is_zst(name: str) -> bool:
    return name.split("?", 1)[0].endswith(".zst")


def decompress_binary(binary):
    """Turn a binary zstd stream into a text line iterator."""
    if zstandard is not None:
        reader = zstandard.ZstdDecompressor().stream_reader(binary)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="\n")
        text._pawn_owned = binary
        return text
    if shutil.which("zstd") is None:
        raise SystemExit(
            "This input is zstd-compressed. Install the zstandard Python package\n"
            "(uv sync) or the zstd program (apt install zstd, or choco install zstd)."
        )
    proc = subprocess.Popen(["zstd", "-dc"], stdin=binary, stdout=subprocess.PIPE)
    if proc.stdout is None:
        raise SystemExit("zstd did not provide an output stream")
    text = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="\n")
    text._pawn_zstd_proc = proc  # closed by close_stream
    return text


def open_input(path: str | None, url: str | None):
    """Open the position stream. The caller closes the returned object."""
    if path and url:
        raise SystemExit("Pass only one of --input and --url.")
    if url:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        resp = urllib.request.urlopen(req)
        if _is_zst(url):
            return decompress_binary(resp)
        return io.TextIOWrapper(resp, encoding="utf-8", errors="replace", newline="\n")
    if path and path != "-":
        if _is_zst(path):
            return decompress_binary(open(path, "rb"))
        return open(path, encoding="utf-8", errors="replace", newline="\n")
    # stdin.buffer avoids the Windows locale encoding (JSON is UTF-8).
    return io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace", newline="\n")


def close_stream(stream) -> None:
    proc = getattr(stream, "_pawn_zstd_proc", None)
    owned = getattr(stream, "_pawn_owned", None)
    try:
        stream.close()
    except Exception:
        pass
    if owned is not None:
        try:
            owned.close()
        except Exception:
            pass
    if proc is not None:
        proc.kill()
        proc.wait()


def main():
    ap = argparse.ArgumentParser(description="Turn the Lichess eval dump into .npz shards.")
    ap.add_argument("--out", default="data/evals")
    ap.add_argument("--input", default=None, help="local .jsonl or .jsonl.zst file (default: stdin)")
    ap.add_argument("--url", default=None, help=f"http(s) .jsonl or .jsonl.zst (the Lichess dump is {EVALS_URL})")
    ap.add_argument("--max", type=int, default=None, help=f"training positions to keep (default {FULL_MAX})")
    ap.add_argument("--small", action="store_true", help=f"preset for the first {SMALL_MAX} training positions")
    ap.add_argument("--shard", type=int, default=None, help=f"positions per train shard (default {FULL_SHARD}, or {SMALL_SHARD} with --small)")
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--skip-lines", type=int, default=0, help="resume a dump that earlier runs consumed")
    ap.add_argument("--first-shard", type=int, default=0)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--jobs", type=int, default=None, help="parser processes (default: CPUs minus 2, at least 1)")
    ap.add_argument("--chunk-lines", type=int, default=CHUNK_LINES, help="lines parsed together (default 20000)")
    args = ap.parse_args()
    args.max, args.shard = resolve_sizes(args.small, args.max, args.shard)
    jobs = worker_count(jobs=args.jobs)
    os.makedirs(args.out, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(
        f"excluding {len(keys)} puzzle positions; "
        f"keeping {args.max} training positions; shard {args.shard}; "
        f"val {0 if args.no_val else args.val}; jobs {jobs}",
        flush=True,
    )

    if args.chunk_lines < 1:
        raise SystemExit("--chunk-lines must be >= 1")
    started = time.perf_counter()
    stream = open_input(args.input, args.url)
    if args.skip_lines:
        for _ in range(args.skip_lines):
            if next(stream, None) is None:
                break
    counted = CountingStream(stream)
    total, shard_i, buf, buf_n = 0, args.first_shard, [], 0
    val_done = args.no_val
    next_report = 200_000

    def take(res) -> bool:
        nonlocal total, shard_i, buf, buf_n, val_done, next_report
        while counted.n >= next_report:
            print(f"read {next_report} lines", flush=True)
            next_report += 200_000
        buf.append(res)
        buf_n += len(res[0])
        if not val_done:
            if buf_n < args.val:
                return False
            save(args.out, "val.npz", buf)
            val_done = True
            print(f"wrote val.npz ({buf_n}) total train {total}", flush=True)
            buf, buf_n = [], 0
            return False
        remaining = args.max - total
        if remaining <= 0:
            return True
        if buf_n < args.shard and buf_n < remaining:
            return False
        if buf_n >= remaining:
            save(args.out, f"train_{shard_i:03d}.npz", buf, keep=remaining)
            total += remaining
            print(f"wrote train_{shard_i:03d}.npz ({remaining}) total train {total}", flush=True)
            buf, buf_n = [], 0
            return True
        name = f"train_{shard_i:03d}.npz"
        save(args.out, name, buf)
        shard_i += 1
        total += buf_n
        print(f"wrote {name} ({buf_n}) total train {total}", flush=True)
        buf, buf_n = [], 0
        return total >= args.max

    try:
        with Pool(jobs, initializer=init_worker, initargs=(keys,)) as pool:
            batch = []
            stopped = False
            for chunk in chunks(counted, args.chunk_lines):
                batch.append(chunk)
                if len(batch) < jobs:
                    continue
                for res in pool.map(parse, batch):
                    if take(res):
                        stopped = True
                        break
                batch = []
                if stopped:
                    break
            if batch and not stopped:
                for res in pool.map(parse, batch):
                    if take(res):
                        break
        if buf and total < args.max:
            save(args.out, f"train_{shard_i:03d}.npz", buf)
            total += buf_n
    finally:
        close_stream(stream)

    elapsed = time.perf_counter() - started
    print(
        f"done: {total} train positions, {counted.n} lines read, {elapsed:.1f}s",
        flush=True,
    )
    # Drop the process so a curl | zstd pipe sees a broken pipe and stops
    # downloading the rest of the dump.
    os._exit(0)


if __name__ == "__main__":
    freeze_support()
    main()
