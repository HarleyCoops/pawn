"""One training step: Muon on block matrices, AdamW elsewhere, loss can fall."""

import numpy as np
import pytest
import torch

from pawn.model import Config, Pawn
from pawn.optim import AdamW, Muon, newton_schulz, pawn_schedule, uses_muon
from train import Trainer, synthetic_split


def test_schedule_matches_mlx_pieces():
    steps, warmup, decay_frac = 1000, 500, 0.25
    sched = pawn_schedule(0.02, steps, warmup, decay_frac)
    assert sched(0) == 0.0
    assert abs(sched(250) - 0.01) < 1e-12
    assert abs(sched(499) - 499 / 500 * 0.02) < 1e-12
    assert sched(500) == 0.02
    assert sched(749) == 0.02
    assert sched(750) == 0.02  # first decay step is still the base
    assert abs(sched(875) - 0.01) < 1e-12
    assert sched(1000) == 0.0


def test_one_training_step_splits_muon_and_adamw():
    torch.manual_seed(0)
    model = Pawn(Config()).to("cpu")
    names = {name: param.ndim for name, param in model.named_parameters()}
    assert uses_muon("blocks.0.qkv.weight", names["blocks.0.qkv.weight"])
    assert uses_muon("blocks.3.gab.compress.weight", names["blocks.3.gab.compress.weight"])
    assert not uses_muon("blocks.0.n1.weight", names["blocks.0.n1.weight"])
    assert not uses_muon("blocks.0.gab.compress.bias", names["blocks.0.gab.compress.bias"])
    assert not uses_muon("templates.weight", names["templates.weight"])
    assert not uses_muon("pq.weight", names["pq.weight"])
    assert not uses_muon("square", names["square"])

    train, _val = synthetic_split(64, seed=1)
    trainer = Trainer(model, muon_lr=0.02, adam_lr=3e-3)
    assert model.blocks[0].qkv.weight.dtype == torch.bfloat16
    assert model.templates.weight.dtype == torch.bfloat16
    assert model.pq.weight.dtype == torch.float32
    assert model.piece.weight.dtype == torch.float32
    assert model.square.dtype == torch.float32
    assert model.norm.weight.dtype == torch.float32

    before = {name: param.detach().clone() for name, param in trainer.master.params.items()}
    boards = torch.from_numpy(train["boards"][:8].astype(np.int64))
    aux = torch.from_numpy(train["aux"][:8].astype(np.int64))
    pol_idx = torch.from_numpy(train["pol_idx"][:8].astype(np.int64))
    pol_p = torch.from_numpy(train["pol_p"][:8].astype(np.float32))
    value = torch.from_numpy(train["value"][:8].astype(np.float32))
    pl, vl, acc = trainer.step(boards, aux, pol_idx, pol_p, value)
    assert np.isfinite([pl, vl, acc]).all()

    proj = "blocks.0.proj.weight"
    delta = trainer.master.params[proj] - before[proj]
    assert torch.isfinite(delta).all()
    assert delta.abs().sum() > 0

    # proj and down are zero-initialized, so step 1 has no gradient into attention.
    # Embeddings and the policy head sit outside that branch and must move.
    for name in ("pq.weight", "square", "piece.weight"):
        assert (trainer.master.params[name] - before[name]).abs().sum() > 0
    assert (trainer.master.params["blocks.0.n1.weight"] - before["blocks.0.n1.weight"]).abs().sum() == 0
    trainer.step(boards, aux, pol_idx, pol_p, value)
    assert (trainer.master.params["blocks.0.n1.weight"] - before["blocks.0.n1.weight"]).abs().sum() > 0
    assert (trainer.master.params["templates.weight"] - before["templates.weight"]).abs().sum() > 0


def test_muon_and_adamw_match_their_update_rules():
    """One step matches the MLX Muon and AdamW formulas (no moment bias correction)."""
    torch.manual_seed(0)
    weight = torch.randn(4, 4)
    grad = torch.randn(4, 4)
    params = {"w": weight.clone()}
    Muon(learning_rate=0.02, weight_decay=0.0).step(params, {"w": grad.clone()})
    momentum = 0.95
    velocity = (1.0 - momentum) * grad
    direction = grad * (1.0 - momentum) + velocity * momentum
    expected = weight - 0.02 * newton_schulz(direction, 5)
    assert torch.allclose(params["w"], expected, atol=1e-6)

    aw = torch.randn(3, 5)
    ag = torch.randn(3, 5)
    ap = {"w": aw.clone()}
    AdamW(learning_rate=3e-3, weight_decay=0.0).step(ap, {"w": ag.clone()})
    first = (1.0 - 0.9) * ag
    second = (1.0 - 0.999) * ag.square()
    adam_expected = aw - 3e-3 * first / (second.sqrt() + 1e-8)
    assert torch.allclose(ap["w"], adam_expected, atol=1e-6)


def test_optimizers_match_mlx_when_installed():
    pytest.importorskip("mlx")
    import mlx.core as mx
    import mlx.optimizers as mlx_opt

    torch.manual_seed(1)
    weight = torch.randn(4, 4)
    grad = torch.randn(4, 4)
    params = {"w": weight.clone()}
    Muon(learning_rate=0.02, weight_decay=0.0).step(params, {"w": grad.clone()})
    updated = mlx_opt.Muon(learning_rate=0.02, weight_decay=0.0).apply_gradients(
        {"w": mx.array(grad.numpy())}, {"w": mx.array(weight.numpy())}
    )
    mx.eval(updated)
    assert np.max(np.abs(params["w"].numpy() - np.array(updated["w"]))) < 1e-5

    aw = torch.randn(3, 5)
    ag = torch.randn(3, 5)
    ap = {"w": aw.clone()}
    AdamW(learning_rate=3e-3, weight_decay=0.0).step(ap, {"w": ag.clone()})
    aupd = mlx_opt.AdamW(learning_rate=3e-3, weight_decay=0.0).apply_gradients(
        {"w": mx.array(ag.numpy())}, {"w": mx.array(aw.numpy())}
    )
    mx.eval(aupd)
    assert np.max(np.abs(ap["w"].numpy() - np.array(aupd["w"]))) < 1e-6


def test_loss_decreases_on_a_fixed_batch():
    torch.manual_seed(2)
    model = Pawn(Config()).to("cpu")
    train, _val = synthetic_split(48, seed=2)
    trainer = Trainer(model, muon_lr=0.02, adam_lr=3e-3)
    boards = torch.from_numpy(train["boards"][:16].astype(np.int64))
    aux = torch.from_numpy(train["aux"][:16].astype(np.int64))
    pol_idx = torch.from_numpy(train["pol_idx"][:16].astype(np.int64))
    pol_p = torch.from_numpy(train["pol_p"][:16].astype(np.float32))
    value = torch.from_numpy(train["value"][:16].astype(np.float32))
    first, _, _ = trainer.step(boards, aux, pol_idx, pol_p, value)
    last = first
    for _ in range(12):
        last, _, _ = trainer.step(boards, aux, pol_idx, pol_p, value)
    assert last < first
