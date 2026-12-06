"""The pod helper must not rent a GPU unless the billing flag is present."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prime_pod  # noqa: E402


def test_print_does_not_run_prime(capsys, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("print must not execute a command")

    monkeypatch.setattr(subprocess, "run", fail)
    code = prime_pod.main(["print", "--id", "abc123", "--image", "ubuntu_22_cuda_12", "--name", "pawn-train"])
    assert code == 0
    out = capsys.readouterr().out
    assert "prime availability list --gpu-count 1" in out
    assert "prime pods create --id abc123 --name pawn-train --image ubuntu_22_cuda_12" in out
    assert "--yes" not in out
    assert "prime pods terminate POD_ID" in out


def test_create_without_billing_flag_does_not_run(capsys, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("create must not run without the billing flag")

    monkeypatch.setattr(subprocess, "run", fail)
    code = prime_pod.main(
        ["create", "--id", "abc123", "--disk-size", "100", "--vcpus", "8", "--memory", "32"]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "spends money" in err


def test_create_command_includes_resources_and_yes():
    command = prime_pod.noninteractive_create_command("abc123", "pawn-train", "ubuntu_22_cuda_12", 100, 8, 32)
    assert command == [
        "prime",
        "pods",
        "create",
        "--id",
        "abc123",
        "--name",
        "pawn-train",
        "--image",
        "ubuntu_22_cuda_12",
        "--disk-size",
        "100",
        "--vcpus",
        "8",
        "--memory",
        "32",
        "--yes",
    ]


def test_bad_name_rejected():
    code = prime_pod.main(["print", "--id", "abc", "--name", "!!!", "--image", "ubuntu_22_cuda_12"])
    assert code == 2
