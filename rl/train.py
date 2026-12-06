"""Train a chess policy with PPO.

    python -m rl.train --opponent random --reward outcome --updates 1 --games 2 --max-plies 8

The supervised recipe in ``train.py`` (the repository root, not this file) is
unchanged. This loop starts from a policy, plays games, and updates from reward.
``--policy pawn`` loads the PyTorch port when that package is importable.
On this branch it raises: the port is ``cursor/pytorch-backend-f0fd``, not merged.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Never

import torch

from rl.config import TrainConfig
from rl.eval import elo_vs_stockfish, puzzle_accuracy
from rl.policy import fresh_policy, parameter_count
from rl.ppo import ppo_update
from rl.rollout import collect_local, collect_parallel, start_pool, stop_pool


def resolve_device(name: str) -> torch.device:
    match name:
        case "cpu":
            return torch.device("cpu")
        case "cuda":
            if not torch.cuda.is_available():
                raise SystemExit("cuda was requested but this machine has no CUDA device")
            return torch.device("cuda")
        case "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        case _:
            return _never(name)


def train(cfg: TrainConfig) -> list[dict]:
    _validate(cfg)
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    policy = _build_policy(cfg).to(device)
    reference, anchor = _load_anchor(cfg, policy)
    reference = reference.to(device).eval()
    for param in reference.parameters():
        param.requires_grad_(False)
    if anchor is not None:
        reference.load_state_dict(anchor)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rows: list[dict] = []
    header = {
        "parameters": parameter_count(policy),
        "device": str(device),
        "policy": cfg.policy,
        "opponent": cfg.opponent,
        "reward": cfg.reward,
        "scorer": cfg.resolved_scorer(),
    }
    print(
        f"rl: {header['parameters']} parameters on {header['device']}, "
        f"policy={cfg.policy}, opponent={cfg.opponent}, reward={cfg.reward}, "
        f"scorer={cfg.resolved_scorer()}",
        flush=True,
    )
    if cfg.log_path:
        folder = os.path.dirname(cfg.log_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(cfg.log_path, "w", encoding="utf-8"):
            pass
    pool = start_pool(cfg) if cfg.workers > 1 and cfg.updates > 0 else None
    try:
        for update in range(cfg.updates):
            started = time.perf_counter()
            policy.eval()
            if pool is None:
                records = collect_local(policy, cfg, update)
            else:
                records = collect_parallel(pool, policy, cfg, update)
            trajectories = [traj for record in records for traj in record.trajectories]
            metrics = ppo_update(policy, reference, optimizer, trajectories, cfg)
            row = _update_row(cfg, records, metrics, time.perf_counter() - started, device, update)
            row["parameters"] = header["parameters"]
            rows.append(row)
            _emit(cfg, row)
    finally:
        if pool is not None:
            stop_pool(pool)
    policy.eval()
    if cfg.puzzles:
        puzzle = puzzle_accuracy(policy, cfg.puzzles, cfg.puzzle_limit)
        puzzle_row = {"kind": "puzzle", "accuracy": puzzle["accuracy"], "n": puzzle["n"], "bands": puzzle["bands"]}
        rows.append(puzzle_row)
        _emit(cfg, puzzle_row)
    if cfg.eval_games > 0:
        match = elo_vs_stockfish(
            policy,
            levels=list(cfg.eval_levels),
            games=cfg.eval_games,
            movetime=cfg.movetime,
            max_plies=cfg.eval_max_plies,
            stockfish_path=cfg.stockfish_path,
            skill=cfg.stockfish_skill,
            temperature=0.0,
            eval_depth=cfg.eval_depth,
        )
        elo_row = {"kind": "elo", "estimated_elo": match["estimated_elo"], "levels": match["levels"]}
        rows.append(elo_row)
        _emit(cfg, elo_row)
    if cfg.save_path:
        folder = os.path.dirname(cfg.save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        torch.save(
            {
                "policy": policy.state_dict(),
                "reference": reference.state_dict(),
                "config": _jsonable(cfg),
            },
            cfg.save_path,
        )
        print(f"saved {cfg.save_path}", flush=True)
    return rows


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="PPO fine-tune for a searchless chess policy")
    parser.add_argument("--opponent", choices=("selfplay", "stockfish", "random"), default="random")
    parser.add_argument("--reward", choices=("outcome", "eval_delta"), default="outcome")
    parser.add_argument("--scorer", choices=("auto", "stockfish", "material", "none"), default="auto")
    parser.add_argument("--policy", choices=("reference", "pawn"), default="reference")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="pawn checkpoint for --policy pawn (needs the PyTorch port on the import path)",
    )
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stockfish-path", default=None)
    parser.add_argument("--stockfish-elo", type=int, default=1320)
    parser.add_argument("--stockfish-skill", type=int, default=None)
    parser.add_argument("--movetime", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=None, help="if set, Stockfish plays at this depth instead of --movetime")
    parser.add_argument("--eval-depth", type=int, default=4)
    parser.add_argument("--puzzles", default=None)
    parser.add_argument("--puzzle-limit", type=int, default=None)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--eval-levels", type=int, nargs="+", default=[1320])
    parser.add_argument("--eval-max-plies", type=int, default=80)
    parser.add_argument("--log", default=None, help="jsonl path for metrics")
    parser.add_argument("--save", default=None)
    parser.add_argument("--load", default=None, help="reference-policy checkpoint to resume")
    args = parser.parse_args(argv)
    return TrainConfig(
        opponent=args.opponent,
        reward=args.reward,
        scorer=args.scorer,
        policy=args.policy,
        updates=args.updates,
        games=args.games,
        workers=args.workers,
        max_plies=args.max_plies,
        lr=args.lr,
        gamma=args.gamma,
        lam=args.lam,
        clip=args.clip,
        vf_coef=args.vf_coef,
        kl_coef=args.kl_coef,
        ent_coef=args.ent_coef,
        ppo_epochs=args.ppo_epochs,
        minibatch=args.minibatch,
        temperature=args.temperature,
        target_kl=args.target_kl,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        device=args.device,
        stockfish_path=args.stockfish_path,
        stockfish_elo=args.stockfish_elo,
        stockfish_skill=args.stockfish_skill,
        movetime=None if args.depth is not None else args.movetime,
        depth=args.depth,
        eval_depth=args.eval_depth,
        puzzles=args.puzzles,
        puzzle_limit=args.puzzle_limit,
        eval_games=args.eval_games,
        eval_levels=list(args.eval_levels),
        eval_max_plies=args.eval_max_plies,
        log_path=args.log,
        save_path=args.save,
        load_path=args.load,
        checkpoint=args.checkpoint,
    )


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


def _build_policy(cfg: TrainConfig) -> torch.nn.Module:
    if cfg.policy == "pawn" and not cfg.checkpoint:
        raise SystemExit("--policy pawn needs --checkpoint PATH")
    if cfg.policy not in ("reference", "pawn"):
        return _never(cfg.policy)
    policy = fresh_policy(cfg.policy, cfg.checkpoint)
    if cfg.policy == "reference" and cfg.load_path:
        blob = torch.load(cfg.load_path, map_location="cpu")
        policy.load_state_dict(blob["policy"] if isinstance(blob, dict) and "policy" in blob else blob)
    return policy


def _load_anchor(cfg: TrainConfig, policy: torch.nn.Module) -> tuple[torch.nn.Module, dict | None]:
    reference = copy.deepcopy(policy)
    anchor = None
    if cfg.load_path and cfg.policy == "reference":
        blob = torch.load(cfg.load_path, map_location="cpu")
        if isinstance(blob, dict) and "reference" in blob:
            anchor = blob["reference"]
    return reference, anchor


def _validate(cfg: TrainConfig) -> None:
    if cfg.updates < 0 or cfg.games < 1 or cfg.max_plies < 1 or cfg.workers < 1:
        raise SystemExit("--updates must be >= 0 and --games, --max-plies, --workers must be >= 1")
    if cfg.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if cfg.opponent not in ("selfplay", "stockfish", "random"):
        raise SystemExit(f"unknown opponent {cfg.opponent}")
    if cfg.reward not in ("outcome", "eval_delta"):
        raise SystemExit(f"unknown reward {cfg.reward}")
    if cfg.device not in ("auto", "cpu", "cuda"):
        raise SystemExit("--device must be auto, cpu, or cuda")


def _update_row(cfg: TrainConfig, records, metrics: dict, seconds: float, device: torch.device, update: int) -> dict:
    transitions = [step for record in records for traj in record.trajectories for step in traj.transitions]
    rewards = [step.reward for step in transitions]
    winners = [record.winner for record in records]
    row = {
        "kind": "update",
        "update": update,
        "device": str(device),
        "opponent": cfg.opponent,
        "reward": cfg.reward,
        "scorer": cfg.resolved_scorer(),
        "games": len(records),
        "transitions": len(transitions),
        "mean_reward": (sum(rewards) / len(rewards)) if rewards else 0.0,
        "mean_abs_reward": (sum(abs(item) for item in rewards) / len(rewards)) if rewards else 0.0,
        "mean_plies": (sum(record.plies for record in records) / len(records)) if records else 0.0,
        "white_wins": sum(item == "white" for item in winners),
        "black_wins": sum(item == "black" for item in winners),
        "draws": sum(item == "draw" for item in winners),
        "truncated": sum(item == "truncated" for item in winners),
        "seconds": round(seconds, 3),
    }
    if cfg.opponent != "selfplay":
        agent = [record.agent_result for record in records]
        row["agent_wins"] = sum(item == "win" for item in agent)
        row["agent_losses"] = sum(item == "loss" for item in agent)
        row["agent_draws"] = sum(item == "draw" for item in agent)
    row.update(metrics)
    return row


def _emit(cfg: TrainConfig, row: dict) -> None:
    line = json.dumps(row)
    print(line, flush=True)
    if not cfg.log_path:
        return
    folder = os.path.dirname(cfg.log_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(cfg.log_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _jsonable(cfg: TrainConfig) -> dict:
    return dict(cfg.__dict__)


def _never(value: Never) -> Never:
    raise AssertionError(f"unhandled variant: {value!r}")


if __name__ == "__main__":
    main()
