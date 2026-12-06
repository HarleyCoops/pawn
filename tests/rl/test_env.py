import chess
import pytest

from rl.env import ChessEnv
from rl.opponents import MaterialScorer, RandomOpponent


MATE_FEN = "7k/8/6K1/8/8/8/8/5Q2 w - - 0 1"
CAPTURE_FEN = "k7/8/8/8/8/8/8/q3Q2K w - - 0 1"


def test_reset_starts_at_the_initial_position():
    env = ChessEnv(mode="random", opponent=RandomOpponent(0), max_plies=8)
    board = env.reset()
    assert board.fen().startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w")


def test_illegal_move_raises():
    env = ChessEnv(mode="random", opponent=RandomOpponent(0))
    env.reset()
    with pytest.raises(ValueError, match="illegal"):
        env.step(chess.Move.from_uci("e2e5"))


def test_mate_in_one_outcome_is_a_win_for_the_mover():
    env = ChessEnv(mode="random", reward_mode="outcome", opponent=RandomOpponent(0), gamma=1.0)
    board = env.reset(fen=MATE_FEN)
    assert board.is_valid()
    result = env.step(chess.Move.from_uci("f1f8"))
    assert result.terminated
    assert result.reward == 1.0
    assert result.info["result"] == "win"
    assert result.board.is_checkmate()


def test_black_agent_lets_the_opponent_move_first():
    env = ChessEnv(mode="random", opponent=RandomOpponent(1), agent_color=chess.BLACK, max_plies=8)
    board = env.reset()
    assert board.turn == chess.BLACK
    assert board.ply() == 1


def test_material_eval_delta_rewards_winning_the_queen():
    scorer = MaterialScorer()
    board = chess.Board(CAPTURE_FEN)
    assert board.is_valid()
    before = scorer.phi(board, chess.WHITE)
    board.push_uci("e1a1")
    after = scorer.phi(board, chess.WHITE)
    assert after > before

    env = ChessEnv(
        mode="random",
        reward_mode="eval_delta",
        opponent=RandomOpponent(0),
        scorer=scorer,
        gamma=1.0,
        max_plies=8,
    )
    env.reset(fen=CAPTURE_FEN)
    result = env.step(chess.Move.from_uci("e1a1"))
    assert result.reward > 0.3
    assert not result.terminated


def test_self_play_step_reports_the_mover_and_defers_the_learning_reward():
    env = ChessEnv(mode="selfplay", reward_mode="outcome", max_plies=4)
    env.reset()
    result = env.step(chess.Move.from_uci("e2e4"))
    assert result.reward == 0.0
    assert result.info["mover"] == "white"
    assert result.board.turn == chess.BLACK
    assert not result.terminated
