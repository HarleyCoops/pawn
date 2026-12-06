"""Board tensors and legal-move indices shared by the reference policy and the adapter.

Move indices match ``pawn.board.uci_to_idx``: 64 * from_square + to_square, with the
board mirrored when Black is to move. Underpromotions are dropped, same as
``pawn.engine.legal_moves``, because the 4096-way head has one slot per from/to pair
and that slot is the queen promotion.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx

N_MOVES = 4096
ILLEGAL_LOGIT = -1.0e9


@dataclass
class PreparedBoards:
    pieces: torch.Tensor  # int64 (B, 64)
    aux: torch.Tensor  # int64 (B, 2) castle, en passant
    flips: list[bool]
    legal: list[dict[int, chess.Move]]


def legal_index_map(board: chess.Board, flip: bool) -> dict[int, chess.Move]:
    """Map a policy index to the legal move it stands for. Queen promotions only."""
    mapping: dict[int, chess.Move] = {}
    for move in board.legal_moves:
        if move.promotion and move.promotion != chess.QUEEN:
            continue
        mapping[uci_to_idx(move.uci(), flip)] = move
    if mapping or not any(board.legal_moves):
        return mapping
    # A position whose only legal moves are underpromotions still needs a slot.
    for move in board.legal_moves:
        mapping[uci_to_idx(move.uci(), flip)] = move
    return mapping


def prepare(boards: list[chess.Board], device: torch.device) -> PreparedBoards:
    pieces: list[np.ndarray] = []
    aux: list[tuple[int, int]] = []
    flips: list[bool] = []
    legal: list[dict[int, chess.Move]] = []
    for board in boards:
        piece, castle, ep, flip = encode_fen(board.fen())
        pieces.append(piece.astype(np.int64, copy=False))
        aux.append((castle, ep))
        flips.append(flip)
        legal.append(legal_index_map(board, flip))
    return PreparedBoards(
        pieces=torch.tensor(np.stack(pieces), dtype=torch.long, device=device),
        aux=torch.tensor(np.asarray(aux, dtype=np.int64), dtype=torch.long, device=device),
        flips=flips,
        legal=legal,
    )


def mask_illegal(logits: torch.Tensor, legal: list[dict[int, chess.Move]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy ``logits`` and set every illegal index to a large negative number.

    Gradients still flow into the legal logits. Softmax then puts (almost) no
    probability on moves the position does not allow.
    """
    if logits.shape[-1] != N_MOVES:
        raise ValueError(f"expected {N_MOVES} move logits, got {tuple(logits.shape)}")
    allowed = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device)
    for row, mapping in enumerate(legal):
        if mapping:
            allowed[row, list(mapping)] = True
    return logits.masked_fill(~allowed, ILLEGAL_LOGIT), allowed
