"""Load and save Pawn.

PyTorch is the default backend on every platform: CUDA if a GPU is visible,
otherwise Apple MPS, otherwise CPU. MLX is an optional extra
(``load(path, backend="mlx")`` or ``PAWN_BACKEND=mlx``). The MLX module is
imported when the package is installed, and skipped when it is not.
"""

import os
from typing import Literal, assert_never

from pawn.config import Config
from pawn.torch_model import Pawn
from pawn.torch_model import load as load_torch
from pawn.torch_model import save as save_torch

__all__ = ["Config", "Pawn", "count_params", "load", "save"]

try:
    # mlx is an optional Mac-only extra. Importing the module imports mlx.
    import pawn.mlx_model as _mlx_model
except ModuleNotFoundError as exc:
    missing = exc.name or ""
    if not missing.startswith("mlx"):
        raise
    _mlx_model = None


def resolve_backend(backend: str | None) -> Literal["torch", "mlx"]:
    if backend is None:
        backend = os.environ.get("PAWN_BACKEND")
    if backend is None or backend == "":
        return "torch"
    backend = backend.lower()
    if backend == "torch" or backend == "mlx":
        return backend
    raise ValueError(f"unknown backend {backend!r}; expected 'torch' or 'mlx'")


def load(path: str, backend: str | None = None, device: str | None = None):
    """Load ``path.safetensors`` and ``path.json``.

    Returns a module whose forward maps ``(boards, aux)`` to
    ``(policy_logits, value_logit)``. The torch module also implements
    ``forward_numpy(pieces, aux)`` for CPU arrays. ``path`` has no extension,
    e.g. ``weights/pawn-1m``.
    """
    chosen = resolve_backend(backend)
    if chosen == "torch":
        return load_torch(path, device=device)
    if chosen == "mlx":
        if device is not None:
            raise ValueError("device is only used by the torch backend")
        if _mlx_model is None:
            raise ImportError(
                "MLX backend requested but mlx is not installed. "
                "On macOS: uv sync --extra mlx. "
                "A Linux CPU build is a separate package (pip install 'mlx[cpu]') and is not a project dependency."
            )
        return _mlx_model.load(path)
    assert_never(chosen)


def save(model, path: str) -> None:
    """Write ``path.safetensors`` and ``path.json``."""
    module = type(model).__module__
    if module.startswith("pawn.torch_model"):
        save_torch(model, path)
        return
    if module.startswith("pawn.mlx_model"):
        if _mlx_model is None:
            raise ImportError("MLX backend requested but mlx is not installed")
        _mlx_model.save(model, path)
        return
    raise TypeError(f"cannot save {type(model)!r}")


def count_params(model) -> int:
    params = model.parameters()
    if isinstance(params, dict):
        if _mlx_model is None:
            raise ImportError("mlx is not installed")
        return _mlx_model.count_params(model)
    return sum(int(param.numel()) for param in params)
