import pytest

from rl.reward import Decision, build_trajectories, gae, step_reward


def test_outcome_reward_is_sparse():
    assert step_reward("outcome", 0.99, 0.2, 0.4, False, 0.0) == 0.0
    assert step_reward("outcome", 0.99, 0.2, 0.4, True, 1.0) == 1.0
    assert step_reward("outcome", 0.99, 0.2, 0.4, True, -1.0) == -1.0


def test_eval_delta_telescopes_at_gamma_one():
    assert step_reward("eval_delta", 1.0, 0.2, 0.5, False, 0.0) == 0.3
    assert step_reward("eval_delta", 1.0, 0.2, 0.0, True, 1.0) == 0.8


def test_gae_terminal_return_matches_the_outcome():
    advantages, returns = gae([0.0, 1.0], [0.2, 0.3], bootstrap=5.0, terminated=True, gamma=1.0, lam=1.0)
    assert advantages == pytest.approx([0.8, 0.7])
    assert returns == pytest.approx([1.0, 1.0])


def test_gae_truncation_bootstraps():
    advantages, returns = gae([0.0], [0.2], bootstrap=0.5, terminated=False, gamma=1.0, lam=1.0)
    assert advantages[0] == pytest.approx(0.3)
    assert returns[0] == pytest.approx(0.5)


def test_build_trajectories_eval_delta_sums_to_result_minus_start():
    decisions = [
        Decision("start", 1, 0.0, 0.0, 0.0, "white"),
        Decision("after-white", 2, 0.0, 0.0, -0.4, "black"),
        Decision("after-black", 3, 0.0, 0.0, 0.4, "white"),
    ]
    trajectories = build_trajectories(
        decisions,
        mode="eval_delta",
        gamma=1.0,
        terminated=True,
        outcome_white=1.0,
        trunc_phi_white=0.0,
        trunc_value_white=0.0,
    )
    white = next(item for item in trajectories if item.player == "white")
    assert abs(sum(step.reward for step in white.transitions) - 1.0) < 1e-9
    assert white.result == "win"
    assert white.terminated
    black = next(item for item in trajectories if item.player == "black")
    assert black.result == "loss"
    assert abs(sum(step.reward for step in black.transitions) - (-1.0 - (-0.4))) < 1e-9


def test_truncated_self_play_bootstraps_with_opposite_signs():
    decisions = [
        Decision("w", 1, -0.1, 0.2, 0.0, "white"),
        Decision("b", 2, -0.2, -0.2, 0.0, "black"),
    ]
    trajectories = build_trajectories(
        decisions,
        mode="outcome",
        gamma=0.99,
        terminated=False,
        outcome_white=None,
        trunc_phi_white=0.0,
        trunc_value_white=0.4,
    )
    white = next(item for item in trajectories if item.player == "white")
    black = next(item for item in trajectories if item.player == "black")
    assert white.bootstrap == 0.4
    assert black.bootstrap == -0.4
    assert white.result == "truncated"
    assert white.transitions[0].reward == 0.0
