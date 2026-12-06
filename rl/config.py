"""Knobs for ``python -m rl.train``. Plain values only, so a worker process can receive them."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    opponent: str = "random"  # selfplay, stockfish, random
    reward: str = "outcome"  # outcome, eval_delta
    scorer: str = "auto"  # auto, stockfish, material, none
    policy: str = "reference"  # reference, or pawn (adapter stub)
    updates: int = 5
    games: int = 8
    workers: int = 1
    max_plies: int = 80
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    kl_coef: float = 0.05
    ent_coef: float = 0.01
    ppo_epochs: int = 4
    minibatch: int = 256
    temperature: float = 1.0
    target_kl: float = 0.05
    max_grad_norm: float = 1.0
    seed: int = 0
    device: str = "auto"
    stockfish_path: str | None = None
    stockfish_elo: int = 1320
    stockfish_skill: int | None = None
    movetime: float | None = 0.05
    depth: int | None = None
    eval_depth: int = 4
    puzzles: str | None = None
    puzzle_limit: int | None = None
    eval_games: int = 0
    eval_levels: list[int] = field(default_factory=lambda: [1320])
    eval_max_plies: int = 80
    log_path: str | None = None
    save_path: str | None = None
    load_path: str | None = None
    checkpoint: str | None = None

    def resolved_scorer(self) -> str:
        if self.scorer != "auto":
            return self.scorer
        if self.reward == "eval_delta":
            return "stockfish"
        return "none"
