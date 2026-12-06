"""Proximal policy optimization with a learned value baseline and a KL anchor.

PPO is the update used here because each game against Stockfish is expensive and
the policy already has a value head. The value head is the baseline: the
advantage is the return minus that prediction, which cuts the noise of a single
win or loss. The clip stops one batch from moving the probabilities too far
from the policy that actually played the moves. A separate KL term pulls toward
the policy the run started from (the pretrained net, once it is plugged in, or
the initial reference weights today), so a few unlucky games cannot erase it.

REINFORCE with a baseline is the same gradient without the clip or the reuse of
each game. GRPO's baseline is the average of a group of samples; that fits a
language model drawing several answers to one prompt. Here the learned value
head is already the baseline, and a chess game is not a tidy group of answers.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import chess
import torch

from rl.config import TrainConfig
from rl.policy import action_logprobs, categorical_kl, dist_stats
from rl.reward import Trajectory, gae


@dataclass
class _Sample:
    fen: str
    move_idx: int
    old_logp: float
    advantage: float
    ret: float
    value: float


def ppo_update(policy, reference, optimizer, trajectories: list[Trajectory], cfg: TrainConfig) -> dict:
    samples = _flatten(trajectories, cfg.gamma, cfg.lam)
    empty = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "kl_to_start": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
        "explained_variance": 0.0,
        "epochs_ran": 0,
        "stopped_early": False,
        "grad_norm": 0.0,
        "mean_return": 0.0,
    }
    if not samples:
        return empty
    _normalize_advantages(samples)
    order = list(range(len(samples)))
    rng = random.Random(cfg.seed + len(samples) * 17)
    totals = {key: 0.0 for key in ("policy_loss", "value_loss", "entropy", "kl_to_start", "approx_kl", "clip_frac", "grad_norm")}
    seen = 0
    epochs_ran = 0
    stopped = False
    policy.train()
    for _epoch in range(cfg.ppo_epochs):
        epochs_ran += 1
        rng.shuffle(order)
        for start in range(0, len(order), max(1, cfg.minibatch)):
            batch = [samples[i] for i in order[start : start + max(1, cfg.minibatch)]]
            stats = _step(policy, reference, optimizer, batch, cfg)
            for key in totals:
                totals[key] += stats[key] * len(batch)
            seen += len(batch)
            if cfg.target_kl > 0 and stats["approx_kl"] > cfg.target_kl:
                stopped = True
                break
        if stopped:
            break
    mean_return = sum(sample.ret for sample in samples) / len(samples)
    explained = _explained_variance(
        [sample.value for sample in samples],
        [sample.ret for sample in samples],
    )
    out = {key: totals[key] / seen for key in totals}
    out["explained_variance"] = explained
    out["epochs_ran"] = epochs_ran
    out["stopped_early"] = stopped
    out["mean_return"] = mean_return
    return out


def _flatten(trajectories: list[Trajectory], gamma: float, lam: float) -> list[_Sample]:
    samples: list[_Sample] = []
    for trajectory in trajectories:
        if not trajectory.transitions:
            continue
        rewards = [step.reward for step in trajectory.transitions]
        values = [step.value for step in trajectory.transitions]
        if not all(_finite(x) for x in rewards + values):
            raise RuntimeError("non-finite reward or value in a trajectory; refusing to update")
        advantages, returns = gae(
            rewards,
            values,
            trajectory.bootstrap,
            trajectory.terminated,
            gamma,
            lam,
        )
        for step, advantage, ret in zip(trajectory.transitions, advantages, returns):
            samples.append(
                _Sample(step.fen, step.move_idx, step.logp, advantage, ret, step.value)
            )
    return samples


def _normalize_advantages(samples: list[_Sample]) -> None:
    if len(samples) < 2:
        return
    mean = sum(sample.advantage for sample in samples) / len(samples)
    var = sum((sample.advantage - mean) ** 2 for sample in samples) / len(samples)
    std = var ** 0.5
    if std <= 1e-6:
        return
    for sample in samples:
        sample.advantage = (sample.advantage - mean) / (std + 1e-8)


def _step(policy, reference, optimizer, batch: list[_Sample], cfg: TrainConfig) -> dict:
    boards = [chess.Board(sample.fen) for sample in batch]
    output = policy.forward_boards(boards)
    move_idx = torch.tensor([sample.move_idx for sample in batch], dtype=torch.long, device=output.logits.device)
    new_logp = action_logprobs(output, move_idx, cfg.temperature)
    old_logp = torch.tensor([sample.old_logp for sample in batch], dtype=torch.float32, device=output.logits.device)
    advantage = torch.tensor([sample.advantage for sample in batch], dtype=torch.float32, device=output.logits.device)
    returns = torch.tensor([sample.ret for sample in batch], dtype=torch.float32, device=output.logits.device)
    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    value_loss = (output.value - returns).pow(2).mean()
    _logp, _probs, entropy = dist_stats(output.logits, output.legal_mask)
    with torch.no_grad():
        ref_out = reference.forward_boards(boards)
    kl = categorical_kl(output.logits, ref_out.logits, output.legal_mask).mean()
    # approx_kl is the non-negative Schulman estimate. It is a diagnostic.
    # The penalty itself is `kl` against the starting policy, not against the
    # policy that generated this batch.
    approx_kl = ((ratio - 1.0) - log_ratio).mean()
    loss = policy_loss + cfg.vf_coef * value_loss + cfg.kl_coef * kl - cfg.ent_coef * entropy.mean()
    if not torch.isfinite(loss):
        raise RuntimeError("PPO loss is not finite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
    optimizer.step()
    outside = (ratio < 1.0 - cfg.clip) | (ratio > 1.0 + cfg.clip)
    return {
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "entropy": float(entropy.mean().detach()),
        "kl_to_start": float(kl.detach()),
        "approx_kl": float(approx_kl.detach()),
        "clip_frac": float(outside.float().mean().detach()),
        "grad_norm": float(grad_norm.detach()),
    }


def _explained_variance(values: list[float], returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    var = sum((item - mean) ** 2 for item in returns) / len(returns)
    if var <= 1e-8:
        return 0.0
    residual = sum((ret - value) ** 2 for value, ret in zip(values, returns)) / len(returns)
    return float(1.0 - residual / var)


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))
