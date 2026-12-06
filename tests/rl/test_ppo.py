import chess
import torch

from pawn.board import encode_fen, uci_to_idx
from rl.config import TrainConfig
from rl.policy import ReferencePolicy, action_logprobs
from rl.ppo import ppo_update
from rl.reward import Trajectory, Transition


def test_ppo_raises_the_probability_of_a_rewarded_move():
    torch.manual_seed(0)
    policy = ReferencePolicy()
    reference = ReferencePolicy()
    reference.load_state_dict(policy.state_dict())
    for param in reference.parameters():
        param.requires_grad_(False)
    board = chess.Board()
    move_idx = uci_to_idx("e2e4", encode_fen(board.fen())[3])
    old = float(action_logprobs(policy.forward_boards([board]), torch.tensor([move_idx]), 1.0).detach())
    step = Transition(board.fen(), move_idx, old, 0.0, 1.0)
    trajectories = [Trajectory("white", [step], True, 0.0, "win") for _ in range(8)]
    cfg = TrainConfig(
        vf_coef=0.0,
        kl_coef=0.0,
        ent_coef=0.0,
        ppo_epochs=4,
        minibatch=8,
        target_kl=10.0,
        lr=0.05,
        temperature=1.0,
        seed=0,
    )
    ppo_update(policy, reference, torch.optim.Adam(policy.parameters(), lr=cfg.lr), trajectories, cfg)
    new = float(action_logprobs(policy.forward_boards([board]), torch.tensor([move_idx]), 1.0).detach())
    assert new > old + 0.2


def test_kl_penalty_is_zero_at_the_start_of_training():
    policy = ReferencePolicy()
    reference = ReferencePolicy()
    reference.load_state_dict(policy.state_dict())
    board = chess.Board()
    move_idx = uci_to_idx("e2e4", encode_fen(board.fen())[3])
    old = float(action_logprobs(policy.forward_boards([board]), torch.tensor([move_idx]), 1.0).detach())
    step = Transition(board.fen(), move_idx, old, 0.0, 0.0)
    cfg = TrainConfig(
        vf_coef=0.0,
        kl_coef=1.0,
        ent_coef=0.0,
        ppo_epochs=1,
        minibatch=4,
        target_kl=0.0,
        lr=1e-4,
        temperature=1.0,
    )
    metrics = ppo_update(
        policy,
        reference,
        torch.optim.Adam(policy.parameters(), lr=cfg.lr),
        [Trajectory("white", [step], True, 0.0, "draw")],
        cfg,
    )
    assert metrics["kl_to_start"] < 1e-5
    assert metrics["epochs_ran"] == 1
    assert metrics["policy_loss"] == metrics["policy_loss"]
