"""Stockfish discovery. These tests do not start a match or load the model."""

import os

import chess.engine
import pytest

from pawn.stockfish import install_hint, rank_name, resolve_stockfish


def test_rank_prefers_avx2_over_the_plain_name():
    assert rank_name("stockfish-windows-x86-64-avx2.exe") < rank_name("stockfish.exe")
    assert rank_name("stockfish-windows-x86-64-avx512.exe") < rank_name("stockfish-windows-x86-64-avx2.exe")


def test_explicit_file(tmp_path):
    exe = tmp_path / "stockfish"
    exe.write_bytes(b"")
    assert resolve_stockfish(str(exe), env={"PATH": ""}, system="Linux") == str(exe)


def test_explicit_directory_picks_the_faster_build(tmp_path):
    folder = tmp_path / "stockfish_17.1"
    folder.mkdir()
    (folder / "stockfish.exe").write_bytes(b"")
    avx = folder / "stockfish-windows-x86-64-avx2.exe"
    avx.write_bytes(b"")
    found = resolve_stockfish(str(tmp_path), env={"PATH": ""}, system="Windows")
    assert found == str(avx)


def test_env_var_beats_path(tmp_path):
    wanted = tmp_path / "from-env"
    wanted.write_bytes(b"")
    other = tmp_path / "bin"
    other.mkdir()
    (other / "stockfish").write_bytes(b"")
    found = resolve_stockfish(
        env={"STOCKFISH_PATH": str(wanted), "PATH": str(other)},
        system="Linux",
    )
    assert found == str(wanted)


def test_which_on_path(tmp_path):
    exe = tmp_path / "stockfish"
    exe.write_bytes(b"")
    exe.chmod(0o755)
    found = resolve_stockfish(env={"PATH": str(tmp_path)}, system="Linux")
    assert found == str(exe)


def test_ubuntu_games_path_when_path_omits_usr_games():
    if not os.path.isfile("/usr/games/stockfish"):
        pytest.skip("this machine has no /usr/games/stockfish")
    found = resolve_stockfish(env={"PATH": "/usr/bin:/bin"}, system="Linux")
    assert found == "/usr/games/stockfish"


def test_windows_chocolatey_layout(tmp_path):
    root = tmp_path / "Program Files" / "ChessEngines" / "stockfish_17.1"
    root.mkdir(parents=True)
    exe = root / "stockfish-windows-x86-64-avx2.exe"
    exe.write_bytes(b"")
    local = tmp_path / "local"
    data = tmp_path / "pd"
    local.mkdir()
    data.mkdir()
    env = {
        "PATH": "",
        "ProgramFiles": str(tmp_path / "Program Files"),
        "ProgramFiles(x86)": str(tmp_path / "missing-x86"),
        "LOCALAPPDATA": str(local),
        "ProgramData": str(data),
    }
    assert resolve_stockfish(env=env, system="Windows") == str(exe)


def test_missing_binary_explains_apt_and_choco():
    with pytest.raises(SystemExit) as raised:
        resolve_stockfish(env={"PATH": "", "ProgramFiles": "/no/such", "ProgramData": "/no/such"}, system="Windows")
    message = str(raised.value)
    assert "apt-get install -y stockfish" in message
    assert "choco install stockfish" in message
    assert "/usr/games/stockfish" in message
    assert "STOCKFISH_PATH" in install_hint("Windows")


def test_system_stockfish_speaks_uci():
    if not os.path.isfile("/usr/games/stockfish"):
        pytest.skip("this machine has no /usr/games/stockfish")
    engine = chess.engine.SimpleEngine.popen_uci(["/usr/games/stockfish"])
    try:
        engine.ping()
    finally:
        engine.quit()
