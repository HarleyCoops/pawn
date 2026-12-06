"""Prompt text and move parsing.

The model sees a FEN and the legal moves, and we ask for one UCI move.
Parsing is deliberately generous about extra words, and strict about whether
the move is legal. An illegal or unreadable reply is not a chess move.
"""

from __future__ import annotations

import re

import chess

from llm_rl.records import ParsedMove

# King-takes-own-rook is an old way to write castling. Standard UCI uses the
# king's destination square (e1g1, not e1h1).
_KING_ROOK_CASTLE = {
    "e1h1": "e1g1",
    "e1a1": "e1c1",
    "e8h8": "e8g8",
    "e8a8": "e8c8",
}

_UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)
_SAN_TOKEN_RE = re.compile(r"[A-Za-z0-9+#=]+")


def fen_key(fen: str) -> str:
    """Board, side, castling, en passant. Ignores halfmove and fullmove clocks."""
    return " ".join(fen.split()[:4])


def side_to_move(fen: str) -> str:
    side = fen.split()[1]
    if side == "w":
        return "white"
    if side == "b":
        return "black"
    raise ValueError(f"FEN side to move must be w or b, got {side!r}")


def legal_uci(board: chess.Board) -> list[str]:
    return sorted(move.uci() for move in board.legal_moves)


def user_prompt(board: chess.Board) -> str:
    fen = board.fen()
    moves = " ".join(legal_uci(board))
    return (
        "Your entire reply is one line: a single legal UCI move, then stop.\n"
        "Example line: e2e4\n"
        "A promotion looks like e7e8q.\n"
        "Do not explain. Do not write a plan, a thought, or any word before the move.\n"
        "\n"
        f"FEN: {fen}\n"
        f"Side to move: {side_to_move(fen)}\n"
        f"Legal moves: {moves}\n"
    )


def canonical_legal_uci(board: chess.Board, raw: str) -> str | None:
    text = raw.strip().lower()
    # Try the standard castling square first. python-chess also accepts the
    # king-takes-rook form and will report that spelling back from uci().
    options = []
    mapped = _KING_ROOK_CASTLE.get(text)
    if mapped is not None:
        options.append(mapped)
    options.append(text)
    for option in options:
        try:
            move = chess.Move.from_uci(option)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move.uci()
    return None


def _san_fallback(board: chess.Board, text: str) -> str | None:
    for token in _SAN_TOKEN_RE.findall(text):
        try:
            move = board.parse_san(token)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move.uci()
    return None


def parse_model_move(board: chess.Board, text: str) -> ParsedMove:
    """Find one move in ``text``.

    The first UCI-shaped token wins, even if later words contain another move.
    If that token is not legal, the reply is illegal (we do not then hunt for
    a SAN move). SAN is only tried when the text has no UCI-shaped token.
    """
    if text is None or not str(text).strip():
        return ParsedMove("unparseable", None)
    match = _UCI_RE.search(str(text))
    if match is not None:
        raw = match.group(1).lower()
        legal = canonical_legal_uci(board, raw)
        if legal is not None:
            return ParsedMove("legal", legal)
        return ParsedMove("illegal", raw)
    san = _san_fallback(board, str(text))
    if san is not None:
        return ParsedMove("legal", san)
    return ParsedMove("unparseable", None)
