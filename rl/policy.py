"""Policies that turn a chess position into legal-move logits and a value.

The learning code talks only to ``forward_boards``. Two implementations live here:

* ``ReferencePolicy`` — a tiny PyTorch net with the same 4096-way move index as
  Pawn. It runs on this branch with no extra package. It is not Pawn.
* ``PawnTorchAdapter`` — wraps the PyTorch port's module. That port is branch
  ``cursor/pytorch-backend-f0fd`` and is not merged here. When
  ``from pawn import load, legal_mask, legal_log_probs`` works,
  ``load_ported_pawn`` uses it. On this branch's MLX ``pawn`` package the
  import fails and ``load_ported_pawn`` raises, so ``--policy reference``
  still trains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol

import chess
import numpy as np
import torch
import torch.nn as nn

from rl.encoding import N_MOVES, PreparedBoards, mask_illegal, prepare

# ---------------------------------------------------------------------------
# ADAPTER
# The PyTorch port (branch cursor/pytorch-backend-f0fd, not merged) exports:
#   load, encode_boards, legal_mask, select_moves, legal_log_probs
# load_ported_pawn uses those when they import. It does not vendor the port
# and it does not import the MLX pawn.model.
# ---------------------------------------------------------------------------


class BoardPolicy(Protocol):
    def forward_boards(self, boards: list[chess.Board]) -> PolicyOutput: ...


@dataclass
class PolicyOutput:
    """One batched forward.

    ``logits`` has shape (B, 4096). Illegal moves are a large negative number,
    not a raw network score. ``value`` estimates the discounted return for the
    side to move (the same player the masked policy is about to move for).
    """

    logits: torch.Tensor
    value: torch.Tensor
    legal_mask: torch.Tensor


@dataclass
class Action:
    move: chess.Move
    move_idx: int
    logp: float
    value: float


def dist_stats(logits: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Log-probs, probs, and per-row entropy. Illegal moves contribute nothing."""
    safe = logits.masked_fill(~legal_mask, -1.0e9)
    logp = torch.log_softmax(safe, dim=-1).masked_fill(~legal_mask, 0.0)
    probs = torch.softmax(safe, dim=-1).masked_fill(~legal_mask, 0.0)
    entropy = -(probs * logp).sum(dim=-1)
    return logp, probs, entropy


def categorical_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, over legal moves. ``p`` is the policy being trained."""
    logp, probs, _ = dist_stats(logits_p, legal_mask)
    logq, _, _ = dist_stats(logits_q, legal_mask)
    return (probs * (logp - logq)).sum(dim=-1)


class ReferencePolicy(nn.Module):
    """Small piece-square net. Same move layout as Pawn, far fewer parameters.

    Each square is a piece embedding plus a square embedding. A bilinear map
    scores from-square / to-square pairs (4096 logits). A linear head on the
    average square vector is the critic. The value head starts at zero so the
    first advantages are just the returns.
    """

    def __init__(self, dim: int = 32, policy_dim: int = 16):
        super().__init__()
        self.policy_dim = policy_dim
        self.piece = nn.Embedding(13, dim)
        self.square = nn.Parameter(torch.randn(64, dim) * 0.02)
        self.castle = nn.Embedding(16, dim)
        self.ep = nn.Embedding(9, dim)
        self.pq = nn.Linear(dim, policy_dim)
        self.pk = nn.Linear(dim, policy_dim)
        self.value_head = nn.Linear(dim, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in (self.piece, self.castle, self.ep):
            nn.init.normal_(embedding.weight, std=0.02)
        for linear in (self.pq, self.pk):
            nn.init.normal_(linear.weight, std=0.02)
            nn.init.zeros_(linear.bias)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def raw(self, pieces: torch.Tensor, aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.piece(pieces) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1])).unsqueeze(1)
        logits = torch.matmul(self.pq(x), self.pk(x).transpose(1, 2))
        logits = logits / math.sqrt(self.policy_dim)
        value = self.value_head(x.mean(dim=1)).squeeze(-1)
        return logits.reshape(pieces.shape[0], N_MOVES), value

    def forward_boards(self, boards: list[chess.Board]) -> PolicyOutput:
        if not boards:
            raise ValueError("forward_boards needs at least one board")
        prepared = prepare(boards, self.square.device)
        return _output_from_raw(*self.raw(prepared.pieces, prepared.aux), prepared)


@dataclass(frozen=True)
class PortedAPI:
    """Callables from the unmerged PyTorch port, when that package is importable."""

    load: Callable
    encode_boards: Callable
    legal_mask: Callable
    legal_log_probs: Callable
    select_moves: Callable


_PORTED: PortedAPI | None | bool = False


def ported_api() -> PortedAPI | None:
    """The torch-port functions, or None on this branch's MLX ``pawn`` package."""
    global _PORTED
    if _PORTED is not False:
        return _PORTED  # type: ignore[return-value]
    try:
        from pawn import encode_boards, legal_log_probs, legal_mask, load, select_moves
    except ImportError:
        _PORTED = None
        return None
    _PORTED = PortedAPI(load, encode_boards, legal_mask, legal_log_probs, select_moves)
    return _PORTED


class PawnTorchAdapter(nn.Module):
    """Glue around a ported Pawn module.

    The module must match the port's forward::

        policy_logits, value_logit = model(pieces, aux)
        # pieces: int64 (B, 64), aux: int64 (B, 2)
        # policy_logits: float (B, 4096), value_logit: float (B,)

    Policy index is ``from_square * 64 + to_square`` from the side to move.
    When the port is importable, the legal mask comes from ``pawn.legal_mask``
    and the policy-gradient log-prob from ``pawn.legal_log_probs``. Pawn's
    value head is a win logit. This adapter maps it with
    ``2 * sigmoid(logit) - 1`` so the critic shares the [-1, 1] scale of a
    win / draw / loss. That is a scale conversion, not a claim that the
    pretrained value already predicts RL returns.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward_boards(self, boards: list[chess.Board]) -> PolicyOutput:
        if not boards:
            raise ValueError("forward_boards needs at least one board")
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        api = ported_api()
        if api is None:
            prepared = prepare(boards, device)
            raw_logits, value_logit = self.model(prepared.pieces, prepared.aux)
            value = 2.0 * torch.sigmoid(value_logit.reshape(-1)) - 1.0
            return _output_from_raw(raw_logits, value, prepared)
        pieces, aux, _flips = api.encode_boards(boards)
        pieces_t = torch.tensor(np.ascontiguousarray(pieces), dtype=torch.long, device=device)
        aux_t = torch.tensor(np.ascontiguousarray(aux), dtype=torch.long, device=device)
        raw_logits, value_logit = self.model(pieces_t, aux_t)
        if raw_logits.shape[-1] != N_MOVES:
            raise ValueError(
                "ported Pawn must return 4096 policy logits, "
                f"got shape {tuple(raw_logits.shape)}"
            )
        mask_np, _flips = api.legal_mask(boards)
        legal = torch.tensor(np.ascontiguousarray(mask_np), dtype=torch.bool, device=device)
        logits = raw_logits.masked_fill(~legal, -1.0e9)
        value = 2.0 * torch.sigmoid(value_logit.reshape(-1)) - 1.0
        return PolicyOutput(logits=logits, value=value, legal_mask=legal)


def load_ported_pawn(checkpoint: str) -> PawnTorchAdapter:
    """Load ``checkpoint`` through the PyTorch port, or raise if it is not importable.

    The port is branch ``cursor/pytorch-backend-f0fd``. It is not merged into
    this branch. This function does not copy that code. It calls
    ``pawn.load`` when that symbol exists.
    """
    api = ported_api()
    if api is None:
        raise NotImplementedError(
            "ADAPTER STUB: this checkout's pawn package does not export the "
            "PyTorch API (load, encode_boards, legal_mask, legal_log_probs, "
            "select_moves). That API is on branch cursor/pytorch-backend-f0fd "
            "and is not merged here. Train with --policy reference. "
            f"Checkpoint was {checkpoint!r}."
        )
    model = api.load(checkpoint)
    if not isinstance(model, nn.Module):
        raise TypeError(f"pawn.load returned {type(model)!r}, expected a torch.nn.Module")
    return PawnTorchAdapter(model)


def fresh_policy(kind: str, checkpoint: str | None = None) -> nn.Module:
    """A new policy of ``kind`` (``reference`` or ``pawn``)."""
    if kind == "reference":
        return ReferencePolicy()
    if kind == "pawn":
        if not checkpoint:
            raise RuntimeError("pawn policy needs a checkpoint path")
        return load_ported_pawn(checkpoint)
    raise AssertionError(f"unhandled policy kind: {kind!r}")


def _output_from_raw(
    raw_logits: torch.Tensor,
    value: torch.Tensor,
    prepared: PreparedBoards,
) -> PolicyOutput:
    logits, legal_mask = mask_illegal(raw_logits, prepared.legal)
    return PolicyOutput(logits=logits, value=value.reshape(-1), legal_mask=legal_mask)


@torch.no_grad()
def select_moves(
    policy: BoardPolicy,
    boards: list[chess.Board],
    *,
    temperature: float = 1.0,
    deterministic: bool = False,
) -> list[Action]:
    """Pick one legal move per board. ``temperature`` 0 or ``deterministic`` is greedy."""
    if not boards:
        return []
    output = policy.forward_boards(boards)
    prepared = prepare(boards, output.logits.device)
    actions_idx: list[int] = []
    for row, mapping in enumerate(prepared.legal):
        if not mapping:
            raise RuntimeError(f"no legal moves in {boards[row].fen()}; the game is already over")
        indices = list(mapping)
        scores = output.logits[row, indices]
        if deterministic or temperature == 0:
            choice = int(torch.argmax(scores).item())
        else:
            probs = torch.softmax(scores / temperature, dim=0)
            choice = int(torch.multinomial(probs, 1).item())
        actions_idx.append(indices[choice])
    index_tensor = torch.tensor(actions_idx, dtype=torch.long, device=output.logits.device)
    # Greedy play stores the untempered log-prob. Sampled play stores the log-prob
    # of the distribution we actually drew from, which is what PPO's ratio needs.
    logp = action_logprobs(output, index_tensor, 0.0 if deterministic else temperature)
    actions: list[Action] = []
    for row, mapping in enumerate(prepared.legal):
        move_idx = actions_idx[row]
        actions.append(
            Action(
                move=mapping[move_idx],
                move_idx=move_idx,
                logp=float(logp[row].item()),
                value=float(output.value[row].item()),
            )
        )
    return actions


def action_logprobs(output: PolicyOutput, move_idx: torch.Tensor, temperature: float) -> torch.Tensor:
    """Log-prob of ``move_idx`` under the masked policy. Temperature 0 means untempered.

    When the PyTorch port is importable this calls its ``legal_log_probs``,
    which is the differentiable log-softmax over legal moves. Otherwise it
    uses the same mask-and-log-softmax implemented in this package.
    """
    scaled = output.logits if temperature == 0 else output.logits / temperature
    api = ported_api()
    if api is None:
        logp, _, _ = dist_stats(scaled, output.legal_mask)
    else:
        logp = api.legal_log_probs(scaled, output.legal_mask)
    return logp.gather(1, move_idx.reshape(-1, 1)).squeeze(1)


@torch.no_grad()
def best_moves(policy: BoardPolicy, boards: list[chess.Board]) -> list[chess.Move]:
    """Greedy legal moves. Puzzle scoring and Elo matches call this."""
    return [action.move for action in select_moves(policy, boards, deterministic=True)]


def parameter_count(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())
