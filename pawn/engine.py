"""Batched move selection with legal-move masking, and puzzle scoring.

The engine talks to any model that implements ``forward_numpy(pieces, aux) ->
(logits float32 (B, 4096), value_logit float32 (B,))``. Torch and MLX both do.
Illegal moves are removed after the forward pass. Underpromotions share the
queen's from/to index, so they are dropped and the engine always promotes to
a queen.
"""

import csv

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx

N_MOVES = 64 * 64


def encode_boards(boards: list[chess.Board]):
    """Stack boards into (pieces (B, 64) int32, aux (B, 2) int32, flips)."""
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int32)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int32)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool):
    """(idx, move) pairs. Underpromotions share the queen's from/to slot, so they are dropped."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


def legal_mask(boards: list[chess.Board]) -> tuple[np.ndarray, list[bool]]:
    """Mask over the 4096 from-to logits, from the side to move.

    Returns ``(mask (B, 4096) bool, flips)``. True means the index is a legal
    queen-promotion-or-better move. An index with no True entry has no legal move.
    """
    if not boards:
        return np.zeros((0, N_MOVES), dtype=bool), []
    mask = np.zeros((len(boards), N_MOVES), dtype=bool)
    flips: list[bool] = []
    for i, board in enumerate(boards):
        flip = encode_fen(board.fen())[3]
        flips.append(flip)
        for idx, _mv in legal_moves(board, flip):
            mask[i, idx] = True
    return mask, flips


def select_moves(logits, legal_mask_arr, temperature: float = 0.0, rng=None):
    """Pick one legal move index per row.

    logits: (B, 4096) numpy or torch. legal_mask_arr: (B, 4096) bool.
    temperature 0 returns argmax, breaking ties toward the lowest index.
    temperature > 0 samples with a numpy Generator (``rng``), matching the
    original engine. Rows with no legal move return -1.
    A torch input returns a torch int64 tensor on the same device; numpy returns numpy.
    """
    torch_in = isinstance(logits, torch.Tensor)
    if torch_in and temperature == 0.0 and rng is None:
        return _select_torch_greedy(logits, legal_mask_arr)
    if torch_in:
        device = logits.device
        idx = _select_numpy(logits.detach().float().cpu().numpy(), _as_numpy_mask(legal_mask_arr), temperature, rng)
        return torch.from_numpy(idx).to(device)
    return _select_numpy(logits, legal_mask_arr, temperature, rng)


def legal_log_probs(logits: torch.Tensor, legal_mask_arr: torch.Tensor) -> torch.Tensor:
    """Differentiable log-softmax over legal moves.

    ``logits`` is (B, 4096), ``legal_mask_arr`` is (B, 4096) bool. Illegal
    entries are filled with a large negative value before the softmax, so their
    probability is 0 and gradients flow only through legal moves. The result is
    float32, even when logits are not.
    """
    if logits.shape != legal_mask_arr.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and mask {tuple(legal_mask_arr.shape)} differ")
    masked = logits.float().masked_fill(~legal_mask_arr.to(dtype=torch.bool), -1e9)
    return torch.log_softmax(masked, dim=-1)


def _as_numpy_mask(mask) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        return mask.detach().cpu().numpy().astype(bool)
    return np.asarray(mask, dtype=bool)


def _select_torch_greedy(logits: torch.Tensor, mask) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor):
        mask = torch.as_tensor(np.asarray(mask, dtype=bool), device=logits.device)
    else:
        mask = mask.to(device=logits.device, dtype=torch.bool)
    scores = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    idx = scores.argmax(dim=-1)
    return idx.masked_fill(~mask.any(dim=-1), -1)


def _select_numpy(logits, mask, temperature: float, rng) -> np.ndarray:
    scores_all = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if scores_all.shape != mask.shape or scores_all.ndim != 2:
        raise ValueError(f"expected logits and mask of shape (B, 4096), got {scores_all.shape} and {mask.shape}")
    out = np.empty(scores_all.shape[0], dtype=np.int64)
    chooser = rng or np.random
    for i in range(scores_all.shape[0]):
        legal = np.flatnonzero(mask[i])
        if legal.size == 0:
            out[i] = -1
            continue
        scores = scores_all[i, legal]
        if temperature > 0:
            z = np.exp((scores - scores.max()) / temperature)
            k = chooser.choice(legal.size, p=z / z.sum())
        else:
            k = int(scores.argmax())
        out[i] = legal[k]
    return out


class Engine:
    def __init__(self, model, batch: int = 512):
        self.model = model
        self.batch = batch

    def logits(self, boards: list[chess.Board]):
        """Policy logits, side-to-move win probability (sigmoid of the value logit), and flips.

        Returns numpy arrays ``(pol (N, 4096) float32, win_prob (N,) float32, flips)``.
        """
        if not boards:
            return np.zeros((0, N_MOVES), np.float32), np.zeros((0,), np.float32), []
        pieces, aux, flips = encode_boards(boards)
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            p, v = self.model.forward_numpy(pieces[i : i + self.batch], aux[i : i + self.batch])
            pol.append(np.asarray(p, dtype=np.float32))
            val.append(1.0 / (1.0 + np.exp(-np.asarray(v, dtype=np.float32))))
        return np.concatenate(pol), np.concatenate(val), flips

    def best_moves(self, boards: list[chess.Board], temperature: float = 0.0, rng=None, avoid_repetition=False):
        """One legal move per board.

        avoid_repetition: when the value head says we're winning (win probability
        above 0.6), skip moves that repeat a position. The model cannot see game
        history, so it otherwise drifts into repetition draws.
        """
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        mask = np.zeros((len(boards), N_MOVES), dtype=bool)
        chosen_from: list[dict[int, chess.Move]] = []
        for i, (board, flip, win_p) in enumerate(zip(boards, flips, val)):
            legal = legal_moves(board, flip)
            if avoid_repetition and win_p > 0.6:
                fresh = []
                for idx, mv in legal:
                    board.push(mv)
                    if not board.is_repetition(2):
                        fresh.append((idx, mv))
                    board.pop()
                legal = fresh or legal
            mapping = dict(legal)
            chosen_from.append(mapping)
            if mapping:
                mask[i, list(mapping)] = True
        picks = select_moves(pol, mask, temperature, rng)
        out = []
        for mapping, pick in zip(chosen_from, picks):
            pick = int(pick)
            if pick < 0:
                raise RuntimeError("position has no legal moves")
            out.append(mapping[pick])
        return out


def puzzle_accuracy(engine: Engine, path: str = "data/puzzles.csv", limit: int | None = None):
    """DeepMind's protocol: Moves[0] is the opponent's move, the model plays every odd ply and
    must match the solution exactly, except that any mating move also counts as solved."""
    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved: list[bool | None] = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
            if mv.uci() != moves[i][ply]:
                boards[i].push(mv)
                solved[i] = boards[i].is_checkmate()
            else:
                boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved_arr = np.array(solved, dtype=bool)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved_arr[m].mean()), int(m.sum()))
    return float(solved_arr.mean()), bands
