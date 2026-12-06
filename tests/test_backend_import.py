"""The training backend is allowed to be missing.

Another change replaces MLX with PyTorch. This job should stay green on either
side of that change, including on a Linux runner where the current MLX wheel
does not load.
"""

import pytest


def test_model_import_or_skip():
    try:
        import pawn.model  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"training backend is not importable in this environment: {exc}")
