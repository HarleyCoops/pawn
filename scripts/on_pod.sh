#!/usr/bin/env bash
# Run this on a Prime Intellect GPU pod, from a clone of HarleyCoops/pawn.
# It installs tools, builds the 1,000,000-position training set, and trains
# only after train.py no longer imports MLX.
# It does not create or terminate a pod.

set -eu

cd "$(dirname "$0")/.."

if [ "$(id -u)" -eq 0 ]; then
  apt-get update
  apt-get install -y stockfish zstd git curl ca-certificates
else
  sudo apt-get update
  sudo apt-get install -y stockfish zstd git curl ca-certificates
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # uv's installer writes this file. It is a shell script, not a Python module.
  # shellcheck disable=SC1091
  . "$HOME/.local/bin/env"
fi

uv sync

mkdir -p data
if [ ! -f data/puzzles.csv ]; then
  curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
fi

# Stream the dump and stop after the small preset. The file is about 22 GB
# compressed; this command does not save the compressed file.
uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst

if grep -q "import mlx" train.py; then
  echo "train.py still imports MLX, so this pod will not start training."
  echo "On the Linux machine used to check this repo, uv sync installed mlx 0.32.5"
  echo "and import mlx.core failed with: ImportError: libmlx.so: cannot open shared object file."
  echo "After the PyTorch port removes those imports, run:"
  echo "  uv run train.py --name pawn1m_small --data data/evals --positions 1000000"
  echo "Checkpoints and the log will be under checkpoints/."
  exit 0
fi

uv run train.py --name pawn1m_small --data data/evals --positions 1000000
echo "Checkpoints and the log are under checkpoints/."
echo "Copy them off the pod before you terminate it. See docs/RUN_ON_PRIME_INTELLECT.md."
