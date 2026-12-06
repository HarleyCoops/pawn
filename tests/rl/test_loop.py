import json
import math
from pathlib import Path

import pytest

from rl.config import TrainConfig
from rl.env import ChessEnv
from rl.opponents import find_stockfish
from rl.policy import ReferencePolicy, ported_api
from rl.rollout import collect_parallel, play_game, start_pool, stop_pool
from rl.train import parse_args, resolve_device, train

CHECKPOINT = str(Path(__file__).resolve().parents[2] / "weights" / "pawn-1m")


def test_self_play_records_both_colors_and_truncates():
    policy = ReferencePolicy()
    env = ChessEnv(mode="selfplay", reward_mode="outcome", max_plies=2, gamma=1.0)
    record = play_game(policy, env, temperature=1.0)
    assert record.winner == "truncated"
    assert record.plies == 2
    assert {traj.player for traj in record.trajectories} == {"white", "black"}
    assert all(len(traj.transitions) == 1 for traj in record.trajectories)
    assert all(traj.transitions[0].reward == 0.0 for traj in record.trajectories)
    assert all(not traj.terminated for traj in record.trajectories)


def test_parallel_workers_play_the_requested_games():
    cfg = TrainConfig(
        opponent="random",
        reward="outcome",
        games=2,
        workers=2,
        max_plies=2,
        seed=0,
        temperature=1.0,
    )
    policy = ReferencePolicy()
    pool = start_pool(cfg)
    try:
        records = collect_parallel(pool, policy, cfg, 0)
    finally:
        stop_pool(pool)
    assert len(records) == 2
    assert all(record.winner == "truncated" for record in records)
    assert all(record.agent_result == "truncated" for record in records)


def test_train_loop_writes_finite_metrics(tmp_path):
    log_path = tmp_path / "run.jsonl"
    cfg = TrainConfig(
        opponent="random",
        reward="outcome",
        updates=1,
        games=1,
        workers=1,
        max_plies=4,
        ppo_epochs=1,
        minibatch=8,
        seed=0,
        log_path=str(log_path),
        device="cpu",
    )
    rows = train(cfg)
    assert rows[0]["kind"] == "update"
    assert rows[0]["device"] == "cpu"
    assert rows[0]["transitions"] >= 1
    assert math.isfinite(rows[0]["policy_loss"])
    assert math.isfinite(rows[0]["value_loss"])
    assert math.isfinite(rows[0]["entropy"])
    assert math.isfinite(rows[0]["kl_to_start"])
    written = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert written[0]["update"] == 0


def test_pawn_policy_flag_hits_the_adapter_stub_or_trains():
    if ported_api() is None:
        cfg = parse_args(
            ["--policy", "pawn", "--checkpoint", CHECKPOINT, "--updates", "1", "--games", "1", "--max-plies", "2"]
        )
        with pytest.raises(NotImplementedError, match="ADAPTER STUB"):
            train(cfg)
        return
    cfg = parse_args(
        [
            "--policy",
            "pawn",
            "--checkpoint",
            CHECKPOINT,
            "--opponent",
            "random",
            "--reward",
            "outcome",
            "--updates",
            "1",
            "--games",
            "2",
            "--workers",
            "2",
            "--max-plies",
            "2",
            "--ppo-epochs",
            "1",
            "--minibatch",
            "8",
            "--device",
            "cpu",
        ]
    )
    rows = train(cfg)
    assert rows[0]["parameters"] > 500_000
    assert rows[0]["games"] == 2
    assert math.isfinite(rows[0]["policy_loss"])
    assert math.isfinite(rows[0]["kl_to_start"])


def test_parse_and_device():
    cfg = parse_args(["--opponent", "selfplay", "--reward", "eval_delta", "--scorer", "material", "--updates", "0"])
    assert cfg.opponent == "selfplay"
    assert cfg.resolved_scorer() == "material"
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


def test_stockfish_eval_delta_step_is_finite():
    pytest.importorskip("chess.engine")
    try:
        path = find_stockfish(None)
    except FileNotFoundError:
        pytest.skip("stockfish is not installed")
    from rl.opponents import Stockfish

    player = Stockfish(path, elo=1320, movetime=0.02, eval_depth=2)
    scorer = Stockfish(path, movetime=None, depth=2, eval_depth=2)
    try:
        env = ChessEnv(
            mode="stockfish",
            reward_mode="eval_delta",
            opponent=player,
            scorer=scorer,
            gamma=1.0,
            max_plies=4,
        )
        board = env.reset()
        result = env.step(next(iter(board.legal_moves)))
        assert math.isfinite(result.reward)
        assert result.info["result"] == "ongoing"
    finally:
        player.close()
        scorer.close()
