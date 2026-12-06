"""A python-chess environment with reset / step.

Versus an opponent, one ``step`` plays the agent's move and then the reply, and
the reward on that step is the agent's reward. In self-play, one ``step`` is a
single ply. The reward used for learning in self-play is assigned when the game
is split into per-color trajectories (``rl.reward.build_trajectories``), because
the player who gets mated usually does not play the last move, and a player's
next state is the position after the opponent replies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import chess

from rl.opponents import MaterialScorer, RandomOpponent, Stockfish
from rl.reward import RewardMode, step_reward

OpponentMode = Literal["selfplay", "stockfish", "random"]


@dataclass
class StepResult:
    board: chess.Board
    reward: float
    terminated: bool
    truncated: bool
    info: dict


@dataclass
class ChessEnv:
    """Single chess game.

    ``mode="selfplay"`` ignores ``opponent`` and pushes one move per step.
    ``mode="random"`` or ``"stockfish"`` treats ``agent_color`` as the learning
    side. ``reset`` makes the opponent move first when it is not the agent's turn.
    """

    mode: OpponentMode = "random"
    reward_mode: RewardMode = "outcome"
    opponent: RandomOpponent | Stockfish | None = None
    scorer: MaterialScorer | Stockfish | None = None
    max_plies: int = 80
    gamma: float = 0.99
    agent_color: chess.Color = chess.WHITE
    board: chess.Board = field(default_factory=chess.Board)
    _origin_ply: int = 0

    def reset(
        self,
        *,
        fen: str | None = None,
        agent_color: chess.Color | None = None,
    ) -> chess.Board:
        self.board = chess.Board(fen) if fen else chess.Board()
        if agent_color is not None:
            self.agent_color = agent_color
        if self.mode != "selfplay" and self.board.turn != self.agent_color:
            if not self._game_over():
                self._reply()
        self._origin_ply = self.board.ply()
        return self.board.copy()

    def step(self, move: chess.Move) -> StepResult:
        if move not in self.board.legal_moves:
            raise ValueError(f"illegal move {move.uci()} in {self.board.fen()}")
        mover = self.board.turn
        phi_before = self._phi(mover)
        self.board.push(move)
        if self.mode == "selfplay":
            return self._finish_self_play(mover, phi_before)
        return self._finish_agent_turn(phi_before)

    def close(self) -> None:
        """Engines are owned by the caller (see ``rl.opponents.Resources``)."""
        return None

    def _finish_agent_turn(self, phi_before: float) -> StepResult:
        if not self._game_over() and self.board.turn != self.agent_color:
            self._reply()
        terminated = self._game_over()
        played = self.board.ply() - self._origin_ply
        truncated = (not terminated) and played >= self.max_plies
        outcome = _outcome(self.board, self.agent_color) if terminated else 0.0
        phi_next = 0.0 if terminated else self._phi(self.agent_color)
        reward = step_reward(self.reward_mode, self.gamma, phi_before, phi_next, terminated, outcome)
        info = {
            "mover": _color_name(self.agent_color),
            "phi_before": phi_before,
            "phi_next": phi_next,
            "outcome": outcome if terminated else None,
            "plies": played,
            "result": _result_name(self.board, self.agent_color) if terminated or truncated else "ongoing",
        }
        return StepResult(self.board.copy(), reward, terminated, truncated, info)

    def _finish_self_play(self, mover: chess.Color, phi_before: float) -> StepResult:
        terminated = self._game_over()
        played = self.board.ply() - self._origin_ply
        # Stop on the starting side's turn so both colors have moved equally often.
        truncated = (
            not terminated
            and played >= self.max_plies
            and self.board.turn == chess.WHITE
        )
        # Learning rewards for self-play are computed from the whole game in
        # build_trajectories. step() still reports the afterstate potential so a
        # caller can see whether the move raised or lowered the eval.
        phi_after = _terminal_phi(self.board, mover) if terminated else self._phi(mover)
        info = {
            "mover": _color_name(mover),
            "phi_before": phi_before,
            "phi_after": phi_after,
            "outcome_white": _outcome(self.board, chess.WHITE) if terminated else None,
            "plies": played,
            "result": _white_result(self.board) if terminated or truncated else "ongoing",
        }
        return StepResult(self.board.copy(), 0.0, terminated, truncated, info)

    def _reply(self) -> None:
        if self.opponent is None:
            raise RuntimeError(f"mode {self.mode} needs an opponent")
        reply = self.opponent.choose(self.board)
        if reply not in self.board.legal_moves:
            raise RuntimeError(f"opponent played illegal move {reply.uci()} in {self.board.fen()}")
        self.board.push(reply)

    def _phi(self, color: chess.Color) -> float:
        if self.reward_mode != "eval_delta":
            return 0.0
        if self.scorer is None:
            raise RuntimeError("eval_delta reward needs a scorer (stockfish or material)")
        return float(self.scorer.phi(self.board, color))

    def _game_over(self) -> bool:
        return self.board.is_game_over(claim_draw=True)


def _color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def _outcome(board: chess.Board, color: chess.Color) -> float:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        raise RuntimeError("outcome requested for a game that is still going")
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == color else -1.0


def _result_name(board: chess.Board, color: chess.Color) -> str:
    if not board.is_game_over(claim_draw=True):
        return "truncated"
    value = _outcome(board, color)
    if value > 0:
        return "win"
    if value < 0:
        return "loss"
    return "draw"


def _white_result(board: chess.Board) -> str:
    if not board.is_game_over(claim_draw=True):
        return "truncated"
    return _result_name(board, chess.WHITE)


def _terminal_phi(board: chess.Board, color: chess.Color) -> float:
    return _outcome(board, color)
