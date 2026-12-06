"""Find a Stockfish executable on Linux, Windows, WSL, and macOS.

play.py imports this. The Elo math stays in play.py.
"""

import os
import platform
import shutil
from collections.abc import Mapping

# Faster official builds sort first. A plain "stockfish" name (distro packages
# and Homebrew) sorts after those, and ahead of anything else.
_BUILD_RANK = (
    "vnni512",
    "avx512",
    "vnni256",
    "avx2",
    "bmi2",
    "popcnt",
    "sse41",
    "modern",
)


def rank_name(name: str) -> tuple:
    lower = name.lower()
    for index, key in enumerate(_BUILD_RANK):
        if key in lower:
            return (0, index, len(lower), lower)
    if lower in {"stockfish", "stockfish.exe"}:
        return (1, 0, len(lower), lower)
    return (2, 0, len(lower), lower)


def looks_like_stockfish(name: str) -> bool:
    lower = name.lower()
    if not lower.startswith("stockfish"):
        return False
    if lower.endswith((".exe", ".bin")):
        return True
    return "." not in lower


def stockfish_in_tree(directory: str, max_depth: int = 3) -> list[str]:
    """Return Stockfish binaries under directory, best build first."""
    if not directory or not os.path.isdir(directory):
        return []
    root_depth = directory.rstrip(os.sep).count(os.sep)
    found = []
    for current, dirnames, filenames in os.walk(directory):
        depth = current.rstrip(os.sep).count(os.sep) - root_depth
        if depth >= max_depth:
            dirnames.clear()
        for name in filenames:
            if looks_like_stockfish(name):
                found.append(os.path.join(current, name))
    found.sort(key=lambda path: rank_name(os.path.basename(path)))
    return found


def linux_candidates() -> list[str]:
    # apt and many other packages install here. Login shells include /usr/games
    # via /etc/environment; sh, Docker, and some CI shells do not.
    return [
        "/usr/games/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/bin/stockfish",
    ]


def windows_candidates(env: Mapping[str, str]) -> list[str]:
    program_files = env.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local = env.get("LOCALAPPDATA", "")
    roots = [
        os.path.join(program_files, "ChessEngines"),
        os.path.join(program_files_x86, "ChessEngines"),
        os.path.join(program_files, "Stockfish"),
        os.path.join(program_files_x86, "Stockfish"),
    ]
    if local:
        roots.append(os.path.join(local, "Programs"))
    found = []
    for root in roots:
        found.extend(stockfish_in_tree(root))
    choco = os.path.join(env.get("ProgramData", r"C:\ProgramData"), "chocolatey", "bin")
    found.extend(stockfish_in_tree(choco, max_depth=1))
    return found


def install_hint(system: str) -> str:
    return f"""Stockfish was not found.

Linux and WSL (Debian or Ubuntu). The package lands at /usr/games/stockfish,
which is not on every shell's PATH. This program checks that path itself.
  sudo apt-get update
  sudo apt-get install -y stockfish

Windows. Chocolatey unzips the official build under
C:\\Program Files\\ChessEngines\\stockfish_<version>\\ and does not put
stockfish.exe on PATH. The file name looks like
stockfish-windows-x86-64-avx2.exe. This program searches that folder.
  choco install stockfish -y
Or download the zip from
https://github.com/official-stockfish/Stockfish/releases
and point at the .exe:
  set STOCKFISH_PATH=C:\\path\\to\\stockfish-windows-x86-64-avx2.exe

macOS:
  brew install stockfish

Any platform: pass --stockfish C:\\path\\to\\stockfish.exe
or export STOCKFISH_PATH to that file.

Detected system: {system}
"""


def _first_file(paths: list[str]) -> str | None:
    for path in paths:
        if path and os.path.isfile(path):
            return path
    return None


def resolve_stockfish(
    explicit: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    system: str | None = None,
) -> str:
    """Return a path to Stockfish, or exit with install notes.

    Order: --stockfish, STOCKFISH_PATH, STOCKFISH (when it is a path),
    the stockfish program on PATH, then platform-specific locations.
    """
    env = os.environ if env is None else env
    system = platform.system() if system is None else system

    if explicit:
        if os.path.isdir(explicit):
            found = _first_file(stockfish_in_tree(explicit))
            if found:
                return found
            raise SystemExit(f"--stockfish directory has no Stockfish binary: {explicit}\n\n{install_hint(system)}")
        if os.path.isfile(explicit):
            return explicit
        raise SystemExit(f"--stockfish is not a file: {explicit}\n\n{install_hint(system)}")

    for key in ("STOCKFISH_PATH", "STOCKFISH"):
        value = env.get(key)
        if not value:
            continue
        if os.path.isdir(value):
            found = _first_file(stockfish_in_tree(value))
            if found:
                return found
            continue
        if os.path.isfile(value):
            return value

    on_path = shutil.which("stockfish", path=env.get("PATH"))
    if on_path:
        return on_path

    if system == "Windows":
        found = _first_file(windows_candidates(env))
    else:
        # Linux, WSL, and macOS. WSL reports itself as Linux.
        found = _first_file(linux_candidates())
        if found is None and system == "Darwin":
            found = _first_file(
                [
                    "/opt/homebrew/bin/stockfish",
                    "/usr/local/bin/stockfish",
                ]
            )
    if found:
        return found
    raise SystemExit(install_hint(system))
