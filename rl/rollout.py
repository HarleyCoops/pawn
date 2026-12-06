"""Play games with the current policy and return trajectories.

``workers=1`` plays inside this process, so the policy can sit on a GPU.
``workers>1`` plays in separate processes. Each process owns its Stockfish
instances (the part that actually uses extra cores) and runs the small policy
on CPU. Weights are copied in at the start of each batch.
"""

from __future__ import annotations

import atexit
import os
import signal
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Never

import chess
import torch

from rl.config import TrainConfig
from rl.env import ChessEnv
from rl.opponents import Resources, open_resources
from rl.policy import fresh_policy, select_moves
from rl.reward import Decision, Trajectory, Transition, build_trajectories

_WORKER: dict = {}


@dataclass
class GameRecord:
    trajectories: list[Trajectory]
    winner: str  # white, black, draw, truncated
    plies: int
    agent_result: str | None


def play_game(
    policy,
    env: ChessEnv,
    *,
    temperature: float,
    deterministic: bool = False,
) -> GameRecord:
    board = env.reset()
    if env.mode == "selfplay":
        return _play_self(policy, env, board, temperature, deterministic)
    if env.mode == "stockfish" or env.mode == "random":
        return _play_agent(policy, env, board, temperature, deterministic)
    return _never(env.mode)


def collect_local(policy, cfg: TrainConfig, update: int) -> list[GameRecord]:
    resources = _resources_for(cfg, cfg.seed + update * 100_003)
    try:
        return [
            _one_game(policy, cfg, resources, update, game)
            for game in range(cfg.games)
        ]
    finally:
        resources.close()


def collect_parallel(
    pool: ProcessPoolExecutor,
    policy,
    cfg: TrainConfig,
    update: int,
) -> list[GameRecord]:
    workers = max(1, min(cfg.workers, cfg.games))
    counts = _split(cfg.games, workers)
    weights = {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}
    tasks = []
    cursor = 0
    for worker_index, count in enumerate(counts):
        specs = []
        for _ in range(count):
            specs.append(_game_spec(cfg, update, cursor))
            cursor += 1
        tasks.append({"weights": weights, "specs": specs, "worker": worker_index})
    records: list[GameRecord] = []
    for batch in pool.map(_worker_play, tasks):
        records.extend(batch)
    return records


def start_pool(cfg: TrainConfig) -> ProcessPoolExecutor:
    ctx = torch.multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(
        max_workers=max(1, min(cfg.workers, cfg.games)),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(cfg,),
    )


def stop_pool(pool: ProcessPoolExecutor) -> None:
    """Stop worker processes without waiting forever.

    A worker that has imported torch, or that still has a Stockfish process,
    does not always exit when the pool asks it to. ``shutdown(wait=True)``
    then blocks the training loop before evaluation. Workers call ``setsid``
    so terminating the process group also stops their Stockfish children.
    """
    processes = list(getattr(pool, "_processes", {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for proc in processes:
        if proc.is_alive():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
    for proc in processes:
        proc.join(timeout=3)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1)


def _worker_init(cfg: TrainConfig) -> None:
    # Own session so stop_pool can signal this worker and its Stockfish children
    # without signaling the parent training process.
    try:
        os.setsid()
    except OSError:
        pass
    torch.set_num_threads(1)
    _WORKER["cfg"] = cfg
    _WORKER["policy"] = fresh_policy(cfg.policy, cfg.checkpoint)
    _WORKER["resources"] = _resources_for(cfg, cfg.seed)
    atexit.register(_WORKER["resources"].close)


def _worker_play(task: dict) -> list[GameRecord]:
    policy = _WORKER["policy"]
    policy.load_state_dict(task["weights"])
    policy.eval()
    cfg: TrainConfig = _WORKER["cfg"]
    resources: Resources = _WORKER["resources"]
    return [
        _one_game(policy, cfg, resources, spec["update"], spec["game"]) for spec in task["specs"]
    ]


def _one_game(policy, cfg: TrainConfig, resources: Resources, update: int, game: int) -> GameRecord:
    spec = _game_spec(cfg, update, game)
    env = ChessEnv(
        mode=spec["mode"],
        reward_mode=cfg.reward,  # type: ignore[arg-type]
        opponent=resources.player,
        scorer=resources.scorer,
        max_plies=cfg.max_plies,
        gamma=cfg.gamma,
        agent_color=spec["agent_color"],
    )
    _seed_policy_draw(cfg.seed + update * 100_003 + game)
    return play_game(policy, env, temperature=cfg.temperature, deterministic=False)


def _game_spec(cfg: TrainConfig, update: int, game: int) -> dict:
    if cfg.opponent == "selfplay":
        color = chess.WHITE
    elif game % 2 == 0:
        color = chess.WHITE
    else:
        color = chess.BLACK
    return {"mode": cfg.opponent, "agent_color": color, "update": update, "game": game}


def _resources_for(cfg: TrainConfig, seed: int) -> Resources:
    elo = None if cfg.stockfish_skill is not None else cfg.stockfish_elo
    return open_resources(
        opponent=cfg.opponent,
        scorer=cfg.resolved_scorer(),
        stockfish_path=cfg.stockfish_path,
        elo=elo,
        skill=cfg.stockfish_skill,
        movetime=cfg.movetime,
        depth=cfg.depth,
        eval_depth=cfg.eval_depth,
        seed=seed,
    )


def _play_agent(policy, env: ChessEnv, board: chess.Board, temperature: float, deterministic: bool) -> GameRecord:
    transitions: list[Transition] = []
    while True:
        action = select_moves(policy, [board], temperature=temperature, deterministic=deterministic)[0]
        fen = board.fen()
        result = env.step(action.move)
        transitions.append(Transition(fen, action.move_idx, action.logp, action.value, result.reward))
        if result.terminated or result.truncated:
            bootstrap = 0.0
            if result.truncated:
                bootstrap = float(policy.forward_boards([result.board]).value[0].item())
            player = "white" if env.agent_color == chess.WHITE else "black"
            trajectory = Trajectory(
                player,  # type: ignore[arg-type]
                transitions,
                result.terminated,
                bootstrap,
                str(result.info["result"]),
            )
            agent_result = str(result.info["result"])
            return GameRecord(
                [trajectory],
                _winner_from_agent(env.agent_color, agent_result),
                int(result.info["plies"]),
                agent_result,
            )
        board = result.board


def _play_self(policy, env: ChessEnv, board: chess.Board, temperature: float, deterministic: bool) -> GameRecord:
    decisions: list[Decision] = []
    while True:
        action = select_moves(policy, [board], temperature=temperature, deterministic=deterministic)[0]
        fen = board.fen()
        result = env.step(action.move)
        decisions.append(
            Decision(
                fen=fen,
                move_idx=action.move_idx,
                logp=action.logp,
                value=action.value,
                phi=float(result.info["phi_before"]),
                color=result.info["mover"],  # type: ignore[arg-type]
            )
        )
        if result.terminated or result.truncated:
            trunc_phi = 0.0
            trunc_value = 0.0
            if result.truncated:
                trunc_value = float(policy.forward_boards([result.board]).value[0].item())
                if env.reward_mode == "eval_delta":
                    if env.scorer is None:
                        raise RuntimeError("eval_delta self-play needs a scorer")
                    trunc_phi = float(env.scorer.phi(result.board, chess.WHITE))
            trajectories = build_trajectories(
                decisions,
                mode=env.reward_mode,
                gamma=env.gamma,
                terminated=result.terminated,
                outcome_white=result.info["outcome_white"],
                trunc_phi_white=trunc_phi,
                trunc_value_white=trunc_value,
            )
            return GameRecord(
                trajectories,
                _winner_from_white(str(result.info["result"])),
                int(result.info["plies"]),
                None,
            )
        board = result.board


def _winner_from_white(result: str) -> str:
    if result == "win":
        return "white"
    if result == "loss":
        return "black"
    if result == "draw":
        return "draw"
    if result == "truncated":
        return "truncated"
    raise AssertionError(f"unhandled white result: {result!r}")


def _winner_from_agent(agent_color: chess.Color, agent_result: str) -> str:
    if agent_result == "truncated":
        return "truncated"
    if agent_result == "draw":
        return "draw"
    white = agent_color == chess.WHITE
    if agent_result == "win":
        return "white" if white else "black"
    if agent_result == "loss":
        return "black" if white else "white"
    raise AssertionError(f"unhandled agent result: {agent_result!r}")


def _split(n: int, workers: int) -> list[int]:
    base, extra = divmod(n, workers)
    return [base + (1 if i < extra else 0) for i in range(workers)]


def _seed_policy_draw(seed: int) -> None:
    torch.manual_seed(seed)


def _never(value: Never) -> Never:
    raise AssertionError(f"unhandled variant: {value!r}")
