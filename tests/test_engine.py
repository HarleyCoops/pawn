"""Legal-move masking and batched selection."""

import math

import chess
import numpy as np
import torch

from pawn.board import uci_to_idx
from pawn.engine import Engine, encode_boards, legal_log_probs, legal_mask, legal_moves, select_moves


class _Scripted:
    def __init__(self, scores: np.ndarray, value: float = 0.0):
        self.scores = np.asarray(scores, dtype=np.float32)
        self.value = value

    def forward_numpy(self, pieces, aux):
        b = pieces.shape[0]
        logits = np.broadcast_to(self.scores, (b, 4096)).copy()
        return logits, np.full(b, self.value, np.float32)


def test_select_moves_skips_illegal_and_breaks_ties_by_lowest_index():
    logits = np.full((2, 4096), -50.0)
    logits[0, 0] = 100.0  # illegal
    logits[0, 10] = 3.0
    logits[0, 4] = 3.0  # tie with 10; lowest index wins
    logits[1, 7] = 9.0
    mask = np.zeros((2, 4096), dtype=bool)
    mask[0, [4, 10, 12]] = True
    mask[1, [1, 7]] = True
    picks = select_moves(logits, mask)
    assert picks.tolist() == [4, 7]
    assert int(select_moves(logits[:1], mask[:1, :])[0]) == 4


def test_select_moves_temperature_stays_inside_the_mask():
    rng = np.random.default_rng(0)
    logits = np.zeros((4, 4096))
    mask = np.zeros((4, 4096), dtype=bool)
    mask[:, [3, 8, 20]] = True
    picks = select_moves(logits, mask, temperature=1.0, rng=rng)
    assert set(np.unique(picks)).issubset({3, 8, 20})
    empty = np.zeros((1, 4096), dtype=bool)
    assert int(select_moves(logits[:1], empty, temperature=0.5, rng=rng)[0]) == -1


def test_torch_and_numpy_greedy_agree():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(5, 4096))
    mask = rng.random((5, 4096)) > 0.9
    mask[:, 0] = True
    numpy_picks = select_moves(logits, mask)
    torch_picks = select_moves(torch.tensor(logits, dtype=torch.float32), torch.tensor(mask))
    assert torch_picks.tolist() == numpy_picks.tolist()


def test_legal_log_probs_ignore_illegal_moves():
    logits = torch.zeros(1, 4096, requires_grad=True)
    mask = torch.zeros(1, 4096, dtype=torch.bool)
    mask[0, 3] = True
    mask[0, 5] = True
    logp = legal_log_probs(logits, mask)
    assert abs(logp[0, 3].item() + math.log(2.0)) < 1e-5
    assert logp[0, 1] < -20
    logp[0, 5].backward()
    assert logits.grad is not None
    assert logits.grad[0, 1].item() == 0.0
    assert logits.grad[0, 3].item() != 0.0
    assert logits.grad[0, 5].item() != 0.0


def test_engine_masks_illegal_and_promotes_to_queen():
    scores = np.full(4096, -1000.0, np.float32)
    scores[0] = 1e6  # a1a1, illegal from the start
    e2e4 = uci_to_idx("e2e4", False)
    scores[e2e4] = 10.0
    engine = Engine(_Scripted(scores))
    start = chess.Board()
    move = engine.best_moves([start])[0]
    assert move in start.legal_moves
    assert move.uci() == "e2e4"

    promo = chess.Board("8/P6k/8/8/8/8/8/7K w - - 0 1")
    assert any(mv.promotion == chess.KNIGHT for mv in promo.legal_moves)
    a7a8 = uci_to_idx("a7a8", False)
    scores[:] = -1000
    scores[a7a8] = 50
    chosen = Engine(_Scripted(scores)).best_moves([promo])[0]
    assert chosen.uci() == "a7a8q"
    indexed = [idx for idx, _mv in legal_moves(promo, False)]
    assert indexed.count(a7a8) == 1


def test_batched_selection_and_black_to_move_orientation():
    scores = np.full(4096, -100.0, np.float32)
    white = chess.Board()
    black = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    pieces, aux, flips = encode_boards([white, black])
    assert flips == [False, True]
    assert pieces.shape == (2, 64)
    assert aux.shape == (2, 2)
    mask, mask_flips = legal_mask([white, black])
    assert mask_flips == flips
    e7e5 = uci_to_idx("e7e5", True)
    assert mask[1, e7e5]
    assert not mask[1, uci_to_idx("e2e4", True)]
    scores[e7e5] = 5
    # White's mask does not include the black-oriented e7e5 index as e2e4.
    moves = Engine(_Scripted(scores)).best_moves([white, black])
    assert moves[0] in white.legal_moves
    assert moves[1].uci() == "e7e5"
    assert Engine(_Scripted(scores)).best_moves([]) == []


def test_public_api_imports():
    import pawn

    assert pawn.load is not None
    assert pawn.select_moves is select_moves
    assert pawn.Engine is Engine
