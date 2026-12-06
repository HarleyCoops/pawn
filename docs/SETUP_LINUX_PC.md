# Set up Pawn on a Linux PC or a Windows PC

Pawn is a small chess program. The chess knowledge lives in a file of numbers called weights. Those weights were learned by showing the program millions of chess positions that Stockfish, a strong chess engine, had already scored.

The original training ran on a MacBook, using a library called MLX that is built for Apple chips. This page is for a Linux computer, a Windows computer, or Windows with WSL (a Linux system that runs inside Windows). You can prepare the training files on any of those. Playing matches needs Stockfish. Training on an NVIDIA graphics card waits for a separate change that replaces MLX with PyTorch. That change is not in `train.py` yet. Details are in the training section below.

A graphics card is not used while you prepare data. Prep is ordinary Python reading a file and writing smaller files.

## Words this page uses

A **terminal** is a window where you type a line and press Enter. The computer runs that line. On Linux it is often called Terminal. On Windows, open **PowerShell**.

A **command** is one of those lines. Each command below is in its own box. Type the line, then press Enter, and wait until the terminal is ready for another line. Do not paste two boxes together.

**Python** is the programming language the scripts are written in. You do not need to write Python to follow this page. You do need the Python interpreter, the program that runs Python files. The tool below installs one for you.

**uv** is a program that downloads Python and the libraries this project needs, and keeps them in a folder named `.venv` inside the project. A library is code somebody else wrote. This project uses NumPy (arrays of numbers), python-chess (the rules of chess), and zstandard (a way to read compressed files). Keeping them in `.venv` means they do not mix with other projects on the computer.

A **repository** is the folder of files for the project, including its history. `git clone` copies that folder onto your computer.

**zstd** is a compression program. The Lichess file is compressed so it is smaller to download. Prep can decompress it itself, so you do not have to install zstd if you use the `--url` command. The Docker images install it anyway.

**Stockfish** is the chess engine Pawn plays against. It is a separate program, not a Python library.

**WSL** is Windows Subsystem for Linux. If you have it, you can follow the Linux section inside the WSL terminal. That is the closest match to the commands that were actually run. The Windows section is for PowerShell without WSL.

## Two sizes

`--max` is how many training positions to keep. The full reproduction uses 180,000,000. `--small` is a preset that keeps the first 1,000,000 training positions.

Positions are kept in order from the start of the Lichess file. The first slice is written to `data/evals/val.npz` and is not counted toward `--max`. The default slice is 100,000 positions, but prep reads the file in chunks of 20,000 lines and keeps the whole chunk that crosses that line. On the measured small run the validation file held 119,991 positions. Every later training row is still the next row in the file. There is no gap.

The last training shard is cut so the training count is exact. `--small` writes 1,000,000 training rows, not "about a million".

## What was measured

These numbers are from one Linux machine on 6 December 2026. It had 4 CPUs (`nproc` printed 4). Prep used the default of 2 worker processes (CPU count minus 2). Nothing here was run on a Windows PC, on WSL, or on an NVIDIA GPU.

| What | Result |
|---|---|
| Puzzle file `data/puzzles.csv` | 4,705,735 bytes. Prep reported 56,488 excluded positions. |
| Lichess dump `https://database.lichess.org/lichess_db_eval.jsonl.zst` | The server's `Content-Length` header was 22,553,228,074 bytes. The file was not downloaded in full. |
| Small prep, pipe | `curl` into `zstd -dc` into `prep.py --small`. Wall clock 10.81 seconds (`/usr/bin/time`). Prep's own timer, which starts after the puzzle file is loaded, was 8.7 seconds. 1,160,000 lines read. 1,000,000 training rows. Validation file: 119,991 rows. |
| Small prep output | 98,565,378 bytes in `val.npz` plus four `train_*.npz` files. That is 88.0 bytes per stored row (98,565,378 / 1,119,991). |
| Small prep memory | Peak sum of `VmRSS` for the `prep.py` processes, sampled twice a second: 282,096 KB (about 276 MB). |
| URL mode, real Lichess host | `prep.py --url https://database.lichess.org/lichess_db_eval.jsonl.zst --max 20000 --val 5000 --jobs 2`. Prep reported 20,000 training rows in 1.8 seconds. `/usr/bin/time` wall clock was 3.90 seconds, which includes loading the puzzle file. |
| Published weights | `weights/pawn-1m.safetensors` is 1,996,117 bytes. |
| Stockfish on this machine | `apt` installed Stockfish 16 at `/usr/games/stockfish`. This shell's `PATH` did not include `/usr/games`, so typing `stockfish` failed. The program answers the UCI `UCI_Elo` option. `play.py` looks in `/usr/games` itself. |
| MLX on this machine | `uv sync` installed `mlx` 0.32.5. `import mlx.core` failed with `ImportError: libmlx.so: cannot open shared object file`. `ldd` on the MLX extension reports `libmlx.so => not found`. `train.py` imports MLX, so it does not start here. Training was not run. |
| CPU image | `docker build -f Dockerfile.cpu -t pawn-cpu .` succeeded. Image size 479 MB. `docker run --rm pawn-cpu python prep.py --help` printed the help text. Inside the image, Stockfish is 15.1 at `/usr/local/bin/stockfish`, and the build's `UCI_Elo` check passed. |
| CUDA image | `docker build -f Dockerfile.cuda -t pawn-cuda .` succeeded. Base image `nvidia/cuda:12.6.3-runtime-ubuntu24.04`. Image size 2.83 GB. `docker run --rm pawn-cuda python prep.py --help` exited 0. zstd, uv, and Stockfish were on `PATH`. The container printed `NVIDIA Driver was not detected` because this machine has no GPU. `--gpus all` was not run. |

During the small pipe run, `curl` printed `curl: (23) Failure writing output to destination`. That happened because prep closed the pipe once it had 1,000,000 training rows, and curl still wanted to write. Prep then printed `done: 1000000 train positions` and exited 0. The curl line is the early stop working, not a failed download.

## Estimates

These were not measured by running the full job or by training. Each one says how it was derived.

| What | Estimate | How it was derived |
|---|---|---|
| Full prep output | About 15.9 GB (15,850,560,000 bytes) | Measured 88.0 bytes per row, times 180,000,000 training rows and 120,000 validation rows. The validation count will land near 120,000 because of the 20,000-line chunk, as it did at 119,991 on the small run. The project README's "~15GB of shards" matches this. |
| Full prep time | About 23 minutes on a machine like the one above | 1,160,000 lines took 8.7 seconds of prep time. The same lines-per-second, applied to the line count implied by 180,120,000 kept rows at the measured keep rate, is about 23 minutes. A slower network than this one makes the full 22.6 GB download the long part. |
| Disk for the full prep | About 20 GB free if you stream and only keep the shards. About 40 GB free if you also save the compressed dump. | Output estimate plus the measured `Content-Length` of the dump. The operating system and the Python libraries need more room on top. |
| Disk for the small prep | Under 1 GB for the data, plus the Python install | The measured output is 99 MB. The compressed dump is not stored when you stream. |
| Prep memory for the full run | Under 2 GB | Prep writes a shard and then drops it. It does not hold all 180,000,000 rows at once. The small run peaked at 276 MB with 250,000-row shards. The full run uses 2,000,000-row shards, about eight times the array payload. This was not measured on a full run. |
| Training memory, small | Under 2 GB of system RAM | `train.py` loads every training row into memory. 1,000,000 rows at 88 bytes is about 88 MB, plus the model. Not measured. |
| Training memory, full | At least 20 GB of system RAM, and 32 GB is a safer plan | 180,000,000 rows at 88 bytes is about 15.8 GB of arrays, and `load_split` in `train.py` allocates that up front. Not measured. The original Mac had 48 GB. |
| GPU memory | An 8 GB NVIDIA card is enough | The model is 0.94 million parameters. The published weight file is 2.0 MB. Activations for the default batch of 1,024 are small next to 8 GB. Not measured. No GPU was available here. |
| Training time | The README reports about 10 hours at about 5,000 positions per second on an M4 Pro, for 180,000,000 positions. At that same rate, 1,000,000 positions is a few minutes. | That rate is the author's report, not a measurement from this setup. An NVIDIA card will not match it exactly. Training was not run here. |

## Linux

### 1. Open a terminal

Open the Terminal application. The line you type runs in whatever folder the terminal is in. `pwd` prints that folder.

```bash
pwd
```

### 2. Install uv

uv's own installer is documented at <https://docs.astral.sh/uv/getting-started/installation/>. This downloads a script and runs it.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The installer puts `uv` in `~/.local/bin`. A new terminal can see it. In the terminal you already have open, load that path.

```bash
source "$HOME/.local/bin/env"
```

Check that it runs.

```bash
uv --version
```

### 3. Get the code

Install git from your distribution if `git` is not found. On Debian or Ubuntu:

```bash
sudo apt-get update
```

```bash
sudo apt-get install -y git
```

Copy the repository and enter the folder. `cd` means "change directory".

```bash
git clone https://github.com/HarleyCoops/pawn.git
```

```bash
cd pawn
```

### 4. Let uv install the libraries

This reads `pyproject.toml` and creates `.venv`. It installs MLX because the Mac training code still lists it. On the machine measured above, that install succeeded and importing MLX still failed. Prep does not import MLX, so you can keep going.

```bash
uv sync
```

### 5. Install Stockfish and zstd

On Debian or Ubuntu, Stockfish is a package. The program file is `/usr/games/stockfish`. A login shell usually has `/usr/games` on its `PATH` because `/etc/environment` lists it. Some other shells, and the Docker images, do not. `play.py` checks `/usr/games/stockfish` even when `PATH` does not.

```bash
sudo apt-get install -y stockfish zstd
```

You can skip the zstd package if you only use `prep.py --url`, because prep decompresses the dump with the Python `zstandard` library. Stockfish is only needed for matches, not for prep.

### 6. Download the puzzle list

Prep refuses to start without this file. It removes every puzzle position from the training data so the puzzle test is fair. `mkdir` creates the `data` folder. `-p` means "do not complain if it already exists".

```bash
mkdir -p data
```

```bash
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
```

### 7. Build the small training set

This streams the Lichess dump and stops after 1,000,000 training positions. It does not save the 22.6 GB compressed file.

```bash
uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

The same job as a pipe, which is what was timed at 10.81 seconds on the 4-CPU machine:

```bash
curl -fsS https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc | uv run prep.py --small
```

When the `done:` line shows `1000000 train positions`, the run finished. A curl message about failing to write output, if you used the pipe, is the early stop described above.

The files are in `data/evals/`. `val.npz` is the validation slice. `train_000.npz`, `train_001.npz`, and so on are the training shards. `--small` uses shards of 250,000 rows, so you get four training files.

A different count is `--max`. This keeps 50,000 training rows and still uses the small shard size only if you also pass `--small`. Without `--small`, the shard size stays 2,000,000, which is fine. `--max` is the cap either way.

```bash
uv run prep.py --max 50000 --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

### 8. Build the full training set

This is the same command without `--small`. The default `--max` is 180,000,000. Plan for the disk and time in the estimates table. The measured small run is the only timing we have.

```bash
uv run prep.py --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

### 9. Train

`train.py` still begins with `import mlx`. On the measured Linux machine that import fails because `libmlx.so` is not in the wheel and not on the system. Do not expect `uv run train.py` to train on Linux or Windows until the PyTorch port replaces those imports.

After that port is merged, the small run is:

```bash
uv run train.py --name pawn1m_small --data data/evals --positions 1000000
```

The full run, which the README describes as about 10 hours on an M4 Pro, is:

```bash
uv run train.py --name pawn1m_180m --data data/evals --positions 180000000
```

`--positions` is how many rows the trainer looks at, which can be larger than the file because it reshuffles and continues. For a first GPU run, set it equal to the number of training rows you actually built (1,000,000 after `--small`). The trainer writes `checkpoints/<name>.log.jsonl` and `checkpoints/<name>_best`. Those names are what `train.py` does today. If the port renames them, read the top of `train.py` or run:

```bash
uv run train.py --help
```

The last training step also scores puzzles. That needs `data/puzzles.csv`. It can take a while even for the small model, because it walks the puzzle file. That behavior is in `train.py` and was not changed here.

### 10. Play matches

This loads the model and then Stockfish. It will fail at the model import for the same MLX reason until the port lands. The Stockfish path is resolved before the model loads, so a missing Stockfish binary fails first, with install notes.

```bash
uv run play.py weights/pawn-1m --levels 1600 1900 2200 --games 200 --avoid-repetition
```

Point at a binary directly:

```bash
uv run play.py weights/pawn-1m --stockfish /usr/games/stockfish --levels 1600 --games 4
```

Or set an environment variable for the rest of the terminal session:

```bash
export STOCKFISH_PATH=/usr/games/stockfish
```

The Elo math in `play.py` is unchanged. The README's warning still applies: the number is for comparing Pawn's own models, not a human rating.

## Windows PowerShell

These Windows steps were not executed on a Windows PC. The Python code they call is the same code tested on Linux, including a fake `C:\Program Files\ChessEngines` tree. Where something is Windows-specific, it is called out.

### 1. Open PowerShell

Open the Start menu, type PowerShell, and open **Windows PowerShell** or **Terminal**. `pwd` prints the current folder.

```powershell
pwd
```

In PowerShell, `curl` is a different command (`Invoke-WebRequest`). Use `curl.exe` when you want the real curl.

### 2. Install uv

This is the Windows installer from <https://docs.astral.sh/uv/getting-started/installation/>.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close PowerShell and open it again so `uv` is on the path. Then check it.

```powershell
uv --version
```

### 3. Install Git if you do not have it

Git's Windows download page is <https://git-scm.com/download/win>. After it is installed, open a new PowerShell.

```powershell
git --version
```

### 4. Get the code

```powershell
git clone https://github.com/HarleyCoops/pawn.git
```

```powershell
cd pawn
```

### 5. Install the Python libraries

```powershell
uv sync
```

Same MLX note as on Linux: the package may install, and `train.py` still will not run until the PyTorch port lands.

### 6. Install Stockfish

Chocolatey is a Windows package manager. If you do not have it, skip to the zip steps. The Chocolatey package `stockfish` 17.1.0, as published on community.chocolatey.org and checked on 6 December 2026, downloads the official `stockfish-windows-x86-64-avx2.zip` and unzips it under `C:\Program Files\ChessEngines\stockfish_17.1\`. It does not put `stockfish.exe` on `PATH`. `play.py` searches `Program Files\ChessEngines` for a file whose name starts with `stockfish` and ends with `.exe`, and prefers the AVX2 (or newer) build when several are present.

```powershell
choco install stockfish -y
```

Without Chocolatey, download the Windows zip from <https://github.com/official-stockfish/Stockfish/releases>. For a typical PC, `stockfish-windows-x86-64-avx2.zip` is the right file. Unzip it, then tell Pawn where the `.exe` is. The name inside the zip looks like `stockfish-windows-x86-64-avx2.exe`.

```powershell
$env:STOCKFISH_PATH = "C:\path\to\stockfish-windows-x86-64-avx2.exe"
```

That lasts for the current PowerShell window. You can also pass `--stockfish` on the `play.py` line, with the path in quotes if it contains spaces.

### 7. Download the puzzle list

```powershell
New-Item -ItemType Directory -Force -Path data
```

```powershell
curl.exe -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
```

### 8. Build the small training set

Use `--url` in PowerShell. A pipe through `zstd` is easy to get wrong because `curl` is not curl. Prep reads the compressed URL itself. zstd the program is optional for this command.

```powershell
uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

The full 180,000,000-position run:

```powershell
uv run prep.py --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

### 9. Train and play

Training is the same wall as on Linux until `train.py` no longer imports MLX. The commands, for after that port, are the same lines as in the Linux training section.

Playing, once the model loads:

```powershell
uv run play.py weights/pawn-1m --levels 1600 --games 4 --avoid-repetition
```

## WSL

WSL was not run here. Inside a WSL terminal, `uname` prints Linux, and the Linux section is the one to follow, including `sudo apt-get install -y stockfish zstd`. You do not need the Windows `.exe`. Stockfish from apt is `/usr/games/stockfish`.

```bash
uname -a
```

## Docker

Two images are defined at the root of the repository.

`Dockerfile.cpu` is Debian with Python 3.12, Stockfish, zstd, curl, git, and uv. It runs `uv sync` for the project libraries. The build checks that Stockfish prints a `UCI_Elo` option.

`Dockerfile.cuda` starts from `nvidia/cuda:12.6.3-runtime-ubuntu24.04`, which is Ubuntu 24.04 so apt's Stockfish is new enough for `UCI_Elo`. uv installs Python 3.12. PyTorch is not baked in. After the training port lands, rebuild the image, or run `uv sync` inside it so you get the versions that port pins.

Build the CPU image. The dot at the end means "the current folder is the source".

```bash
docker build -f Dockerfile.cpu -t pawn-cpu .
```

Build the CUDA image. This downloads a large NVIDIA base image. The build itself does not need a GPU. Running a process on the GPU does.

```bash
docker build -f Dockerfile.cuda -t pawn-cuda .
```

Check that prep's help text runs in the CPU image.

```bash
docker run --rm pawn-cpu python prep.py --help
```

The same check in the CUDA image, without a GPU:

```bash
docker run --rm pawn-cuda python prep.py --help
```

On a machine with an NVIDIA driver and the NVIDIA container toolkit, add `--gpus all` when you want the container to see the card. That flag was not tested here. This machine has no `nvidia-smi`.

```bash
docker run --rm --gpus all -it pawn-cuda bash
```

`-it` keeps a terminal open inside the container. The working folder is `/workspace`. Stockfish is on the path as `/usr/local/bin/stockfish`, which is a link to `/usr/games/stockfish`.

## Dev container

If you use VS Code or Cursor dev containers, two configs are included.

`.devcontainer/devcontainer.json` builds `Dockerfile.cpu`.

`.devcontainer/cuda/devcontainer.json` builds `Dockerfile.cuda` and asks Docker for GPUs (`--gpus all`). The GPU requirement is optional so the container can still be created when you only need a shell.

Open the repository in a dev container and pick the CPU one unless you are on a GPU machine.

## When something fails

**`Puzzle file not found`**. You have not done the `curl` that writes `data/puzzles.csv`, or the terminal is not in the `pawn` folder. Run `pwd` and check.

**`import mlx` / `libmlx.so`**. Expected on Linux and Windows until the PyTorch port. Prep and the Stockfish path check do not need MLX.

**`Stockfish was not found`**. Install it with the command for your system, or set `STOCKFISH_PATH` to the file, not to the folder (a folder also works if a Stockfish binary is inside it).

**Prep seems to hang with no output**. The puzzle file loads first, which took a couple of seconds on the measured run. After that, a line like `read 200000 lines` prints every 200,000 lines. On a slow disk or network the first of those can take a minute.

**The training count is a little past a round number of validation rows**. Validation keeps a whole 20,000-line chunk. Training `--max` is exact.
