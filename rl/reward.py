"""Rewards, trajectory credit, and generalized advantage estimation.

Two reward modes:

* ``outcome`` — 0 until the game ends, then +1 / 0 / -1. This is the real
  objective (did you win?), and it is sparse.
* ``eval_delta`` — potential-based shaping from a position evaluation.
  Phi(s) is a number in [-1, 1] for the player about to move (Stockfish's
  win probability, rescaled, or the toy material scorer). The reward on a
  step is ``gamma * Phi(next) - Phi(now)``. At a terminal position Phi is the
  game result, not an engine eval. With gamma = 1 the rewards along a game
  add up to ``result - Phi(start)``, so the policy is still aimed at the
  result, with a hint on every move.

Self-play stores one trajectory per color. A player's "next state" is the
next position where that player is to move (after the opponent replies).
The opponent who does not play the last move still receives the result on
their last decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Never

RewardMode = Literal["outcome", "eval_delta"]
ColorName = Literal["white", "black"]


def _never(value: Never) -> Never:
    raise AssertionError(f"unhandled variant: {value!r}")


def step_reward(
    mode: RewardMode,
    gamma: float,
    phi_now: float,
    phi_next: float,
    terminated: bool,
    outcome: float,
) -> float:
    """Reward for one decision of one player.

    ``phi_next`` is the potential of the next state when the game continues
    (including a truncated state). ``outcome`` is +1 / 0 / -1 when ``terminated``.
    """
    if mode == "outcome":
        return outcome if terminated else 0.0
    if mode == "eval_delta":
        target = outcome if terminated else phi_next
        return gamma * target - phi_now
    return _never(mode)


@dataclass
class Decision:
    fen: str
    move_idx: int
    logp: float
    value: float
    phi: float
    color: ColorName


@dataclass
class Transition:
    fen: str
    move_idx: int
    logp: float
    value: float
    reward: float


@dataclass
class Trajectory:
    player: ColorName
    transitions: list[Transition]
    terminated: bool
    bootstrap: float
    result: str  # win, loss, draw, truncated — from this player's side


def build_trajectories(
    decisions: list[Decision],
    *,
    mode: RewardMode,
    gamma: float,
    terminated: bool,
    outcome_white: float | None,
    trunc_phi_white: float,
    trunc_value_white: float,
) -> list[Trajectory]:
    """Turn a game's decisions into one trajectory per color that moved.

    On a truncated game the board is left with White to move. White bootstraps
    with ``trunc_value_white`` (the critic for the side to move). Black's last
    decision already handed that position to White, so Black bootstraps with
    the zero-sum flip, ``-trunc_value_white``.
    """
    if terminated and outcome_white is None:
        raise ValueError("a finished game needs an outcome for White")
    trajectories: list[Trajectory] = []
    for color, sign in (("white", 1.0), ("black", -1.0)):
        mine = [d for d in decisions if d.color == color]
        if not mine:
            continue
        outcome = 0.0 if outcome_white is None else sign * outcome_white
        transitions: list[Transition] = []
        for index, decision in enumerate(mine):
            last = index == len(mine) - 1
            if not last:
                phi_next = mine[index + 1].phi
                reward = step_reward(mode, gamma, decision.phi, phi_next, False, 0.0)
            elif terminated:
                reward = step_reward(mode, gamma, decision.phi, 0.0, True, outcome)
            else:
                phi_next = sign * trunc_phi_white
                reward = step_reward(mode, gamma, decision.phi, phi_next, False, 0.0)
            transitions.append(
                Transition(decision.fen, decision.move_idx, decision.logp, decision.value, reward)
            )
        if terminated:
            bootstrap = 0.0
            if outcome > 0:
                result = "win"
            elif outcome < 0:
                result = "loss"
            else:
                result = "draw"
        else:
            bootstrap = sign * trunc_value_white
            result = "truncated"
        trajectories.append(Trajectory(color, transitions, terminated, bootstrap, result))
    return trajectories


def gae(
    rewards: list[float],
    values: list[float],
    bootstrap: float,
    terminated: bool,
    gamma: float,
    lam: float,
) -> tuple[list[float], list[float]]:
    """Advantages and returns for one trajectory.

    ``values[t]`` is the critic's estimate at the state that chose the action.
    ``bootstrap`` is the critic at the state after the last action. It is ignored
    when the game really ended (``terminated``), because there is no next state.
    """
    if len(rewards) != len(values):
        raise ValueError("rewards and values must have the same length")
    advantages = [0.0] * len(rewards)
    running = 0.0
    next_value = 0.0 if terminated else bootstrap
    for t in reversed(range(len(rewards))):
        mask = 0.0 if terminated and t == len(rewards) - 1 else 1.0
        delta = rewards[t] + gamma * next_value * mask - values[t]
        running = delta + gamma * lam * mask * running
        advantages[t] = running
        next_value = values[t]
    returns = [adv + value for adv, value in zip(advantages, values)]
    return advantages, returns
