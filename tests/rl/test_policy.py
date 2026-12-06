import sys
from pathlib import Path

import chess
import pytest
import torch
import torch.nn as nn

from rl.policy import (
    PawnTorchAdapter,
    ReferencePolicy,
    action_logprobs,
    best_moves,
    categorical_kl,
    load_ported_pawn,
    parameter_count,
    ported_api,
    select_moves,
)

CHECKPOINT = str(Path(__file__).resolve().parents[2] / "weights" / "pawn-1m")


def test_rl_package_does_not_import_mlx():
    import rl.eval  # noqa: F401
    import rl.train  # noqa: F401

    # The torch port, when it is on the path, loads pawn.model on purpose.
    # Neither checkout should pull in the MLX runtime just to import rl.
    assert "mlx" not in sys.modules
    assert "mlx.core" not in sys.modules
    assert "pawn.mlx_model" not in sys.modules


def test_reference_policy_masks_illegal_moves_and_stays_small():
    policy = ReferencePolicy()
    board = chess.Board()
    output = policy.forward_boards([board])
    assert output.logits.shape == (1, 4096)
    assert output.value.shape == (1,)
    legal = int(output.legal_mask.sum())
    assert legal == sum(1 for mv in board.legal_moves if not mv.promotion or mv.promotion == chess.QUEEN)
    assert torch.all(output.logits[~output.legal_mask] < -1e8)
    assert torch.all(output.logits[output.legal_mask] > -1e3)
    count = parameter_count(policy)
    assert 1_000 < count < 20_000


def test_samples_are_legal_moves():
    policy = ReferencePolicy()
    board = chess.Board()
    for _ in range(20):
        action = select_moves(policy, [board], temperature=1.0)[0]
        assert action.move in board.legal_moves


def test_kl_is_zero_for_identical_policies():
    policy = ReferencePolicy()
    other = ReferencePolicy()
    other.load_state_dict(policy.state_dict())
    board = chess.Board()
    left = policy.forward_boards([board])
    right = other.forward_boards([board])
    kl = categorical_kl(left.logits, right.logits, left.legal_mask)
    assert float(kl.detach()) < 1e-5


def test_adapter_masks_and_scales_a_zero_value_logit():
    class Zeros(nn.Module):
        def forward(self, pieces, aux):
            batch = pieces.shape[0]
            return torch.zeros(batch, 4096), torch.zeros(batch)

    output = PawnTorchAdapter(Zeros()).forward_boards([chess.Board()])
    assert torch.all(output.logits[output.legal_mask] == 0)
    assert torch.all(output.logits[~output.legal_mask] < -1e8)
    assert torch.allclose(output.value, torch.zeros(1))


def test_underpromotions_do_not_get_their_own_index():
    board = chess.Board("8/P7/8/8/8/8/k7/4K3 w - - 0 1")
    assert board.is_valid()
    output = ReferencePolicy().forward_boards([board])
    queen = [mv for mv in board.legal_moves if mv.promotion == chess.QUEEN]
    under = [mv for mv in board.legal_moves if mv.promotion and mv.promotion != chess.QUEEN]
    assert queen and under
    assert int(output.legal_mask.sum()) == sum(
        1 for mv in board.legal_moves if not mv.promotion or mv.promotion == chess.QUEEN
    )


def test_ported_pawn_loader_uses_the_torch_api_or_stays_a_stub():
    if ported_api() is None:
        with pytest.raises(NotImplementedError, match="ADAPTER STUB"):
            load_ported_pawn(CHECKPOINT)
        return
    adapter = load_ported_pawn(CHECKPOINT)
    board = chess.Board()
    output = adapter.forward_boards([board])
    assert output.logits.shape == (1, 4096)
    assert int(output.legal_mask.sum()) >= 20
    assert torch.all(output.logits[~output.legal_mask] < -1e8)
    assert torch.isfinite(output.value).all()
    assert float(output.value.abs().detach()) <= 1.0
    move = best_moves(adapter, [board])[0]
    assert move in board.legal_moves
    adapter.train()
    scored = adapter.forward_boards([board])
    legal_idx = scored.legal_mask[0].nonzero(as_tuple=False)[:1, 0]
    logp = action_logprobs(scored, legal_idx.reshape(1), 1.0)
    logp.sum().backward()
    grad = sum(float(param.grad.abs().sum()) for param in adapter.parameters() if param.grad is not None)
    assert grad > 0
    assert parameter_count(adapter) > 500_000
