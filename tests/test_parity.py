"""Shipped weights load into PyTorch and match the MLX reference forward."""

import chess
import numpy as np
import pytest
import torch

from pawn.board import uci_to_idx
from pawn.engine import Engine, encode_boards, legal_mask
from pawn.model import count_params, load, save

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/pppq1ppp/2n1bn2/2bpp3/4P3/2NP1N2/PPP1BPPP/R1BQK2R w KQkq - 0 8",
    "4k3/8/8/8/8/8/4p3/4K2r w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "8/8/8/3k4/8/3K4/8/4R3 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/8/8/8/6k1/4p3/6K1 b - - 0 1",
]

# Filled in after the MLX comparison. The test below also recomputes the live
# MLX forward when mlx is installed, so this file is the regression anchor.
FIXTURE = "tests/fixtures/mlx_reference.npz"
# bf16 residual activations in this net sit near 1e3, where two bf16 matmuls
# differ by a few ulps. After the final norm that is a small logit error.
# These caps are above the error measured against MLX 0.32.5 on this fixture.
ATOL_LOGITS = 2.0
ATOL_VALUE = 0.25
MEAN_LOGIT_ATOL = 0.15


def _boards():
    return [chess.Board(fen) for fen in FENS]


def test_shipped_weights_param_count_and_dtype_split():
    model = load("weights/pawn-1m", device="cpu")
    assert count_params(model) == 942_057
    assert model.blocks[0].qkv.weight.dtype == torch.bfloat16
    assert model.blocks[7].down.weight.dtype == torch.bfloat16
    assert model.blocks[0].gab.norm1.weight.dtype == torch.bfloat16
    assert model.templates.weight.dtype == torch.bfloat16
    assert model.templates.bias.dtype == torch.bfloat16
    assert model.piece.weight.dtype == torch.float32
    assert model.square.dtype == torch.float32
    assert model.castle.weight.dtype == torch.float32
    assert model.ep.weight.dtype == torch.float32
    assert model.norm.weight.dtype == torch.float32
    assert model.pq.weight.dtype == torch.float32
    assert model.pk.weight.dtype == torch.float32
    assert model.v1.weight.dtype == torch.float32
    assert model.v2.weight.dtype == torch.float32
    assert model.v3.weight.dtype == torch.float32
    assert model.blocks[0].qkv.weight.shape == (288, 96)
    assert model.templates.weight.shape == (4096, 16)
    assert tuple(model.square.shape) == (64, 96)


def test_forward_matches_mlx_fixture_and_legal_argmax():
    ref = np.load(FIXTURE)
    assert list(ref["fens"]) == FENS
    model = load("weights/pawn-1m", device="cpu")
    pieces, aux, flips = encode_boards(_boards())
    logits, value = model.forward_numpy(pieces, aux)
    delta = np.abs(logits - ref["logits"])
    assert delta.max() <= ATOL_LOGITS, float(delta.max())
    assert delta.mean() <= MEAN_LOGIT_ATOL, float(delta.mean())
    assert np.abs(value - ref["values"]).max() <= ATOL_VALUE
    assert (logits.argmax(-1) == ref["logits"].argmax(-1)).all()
    moves = Engine(model).best_moves(_boards())
    mask, _mask_flips = legal_mask(_boards())
    for board, move, row, row_mask, flip in zip(_boards(), moves, logits, mask, flips):
        assert move in board.legal_moves
        legal = np.flatnonzero(row_mask)
        picked = int(legal[int(row[legal].argmax())])
        assert picked == uci_to_idx(move.uci(), flip)


def test_save_load_roundtrip(tmp_path):
    model = load("weights/pawn-1m", device="cpu")
    boards = _boards()
    pieces, aux, _flips = encode_boards(boards)
    a, va = model.forward_numpy(pieces, aux)
    path = tmp_path / "pawn"
    save(model, str(path))
    again = load(str(path), device="cpu")
    b, vb = again.forward_numpy(pieces, aux)
    assert np.array_equal(a, b)
    assert np.array_equal(va, vb)


def test_live_mlx_matches_torch_when_installed():
    pytest.importorskip("mlx")
    # Optional extra: this module imports mlx at import time, so it stays inside the test.
    from pawn.mlx_model import load as load_mlx

    torch_model = load("weights/pawn-1m", device="cpu")
    mlx_model = load_mlx("weights/pawn-1m")
    pieces, aux, _flips = encode_boards(_boards())
    got_l, got_v = torch_model.forward_numpy(pieces, aux)
    ref_l, ref_v = mlx_model.forward_numpy(pieces, aux)
    delta = np.abs(got_l - ref_l)
    assert delta.max() <= ATOL_LOGITS, float(delta.max())
    assert delta.mean() <= MEAN_LOGIT_ATOL, float(delta.mean())
    assert np.abs(got_v - ref_v).max() <= ATOL_VALUE
