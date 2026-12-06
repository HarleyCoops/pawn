"""Searchless chess transformer.

PyTorch is the default backend (CUDA, then Apple MPS, then CPU). MLX is an
optional macOS extra: ``load(path, backend="mlx")`` or ``PAWN_BACKEND=mlx``.

Importable API for training and for an RL loop::

    from pawn import load, Engine, legal_mask, select_moves, legal_log_probs

    model = load("weights/pawn-1m")              # torch.nn.Module on CUDA, MPS, or CPU
    logits, value = model(boards, aux)           # (B, 4096) logits, (B,) win logit
    logits, value = model.forward_numpy(pieces, aux)

    mask, flips = legal_mask(chess_boards)       # (B, 4096) bool, side to move
    index = select_moves(logits, mask)           # (B,) legal from-to indices
    logp = legal_log_probs(logits, mask_tensor)  # differentiable, for a policy gradient
    moves = Engine(model).best_moves(chess_boards)

``boards`` / ``pieces`` are (B, 64) integer piece ids from ``encode_boards``
or ``pawn.board.encode_fen``, always from the side to move. ``aux`` is
(B, 2): castling bucket and en-passant file. Policy index is
``from_square * 64 + to_square`` in that same orientation. The value head is
a logit; ``Engine.logits`` applies a sigmoid and returns a win probability.
"""

from pawn.engine import Engine, encode_boards, legal_log_probs, legal_mask, puzzle_accuracy, select_moves
from pawn.model import Config, Pawn, count_params, load, save

__all__ = [
    "Config",
    "Engine",
    "Pawn",
    "count_params",
    "encode_boards",
    "legal_log_probs",
    "legal_mask",
    "load",
    "puzzle_accuracy",
    "save",
    "select_moves",
]
