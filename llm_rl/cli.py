"""Command line for the estimate, the mock loop, and a live run.

Live training is off unless three things are true together: ``TINKER_API_KEY``
is set, the command is ``train`` or ``sft`` or ``compare``, and you passed
``--spend``. ``--spend`` is the confirmation that the conservative dollar
estimate may be billed. This tool still stops at the step cap and the token cap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict, replace
from typing import Literal, Sequence

from llm_rl.config import DEFAULT_MODEL, CapError, RunConfig, free_smoke_config
from llm_rl.cost import ceiling_blocks, estimate_run, require_under_ceiling
from llm_rl.data import build_examples, load_lichess, load_puzzles, puzzle_position_keys
from llm_rl.loop import Trainer, run_grpo
from llm_rl.metrics import puzzle_accuracy, score_policy_on_examples
from llm_rl.mock_client import MockTrainer
from llm_rl.pricing import learning_rate
from llm_rl.records import RunSummary
from llm_rl.rewards import StockfishAnalyser
from llm_rl.sft import SftTrainer, run_sft
from llm_rl.tinker_client import MissingApiKeyError, TinkerTrainer, require_api_key

Mode = Literal["estimate", "mock", "refuse", "live"]


def decide_mode(has_key: bool, spend: bool, dry_run: bool, mock: bool) -> Mode:
    if dry_run:
        return "estimate"
    if mock:
        return "mock"
    if not has_key:
        return "refuse"
    if not spend:
        return "estimate"
    return "live"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=None, help=f"Tinker model id. Default: {DEFAULT_MODEL}")
    parser.add_argument(
        "--smoke-free",
        action="store_true",
        help="Use Inkling 2 Mini's free id and its larger but still finite caps.",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--hard-max-steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--hard-max-tokens", type=int, default=None)
    parser.add_argument("--groups", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=None)
    parser.add_argument("--assumed-prompt-tokens", type=int, default=None)
    parser.add_argument("--sft-steps", type=int, default=None)
    parser.add_argument("--hard-max-sft-steps", type=int, default=None)
    parser.add_argument("--effort", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--loss", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--eval-fraction", type=float, default=None)
    parser.add_argument("--accept-estimated-cost", action="store_true")
    parser.add_argument("--puzzle-reward", action="store_true")
    parser.add_argument("--data", default=None, help="Lichess-shaped JSONL. One JSON object per line.")
    parser.add_argument("--puzzles", default=None, help="DeepMind puzzles.csv.")
    parser.add_argument("--max-positions", type=int, default=None)


def config_from_args(args: argparse.Namespace) -> RunConfig:
    cfg = free_smoke_config() if args.smoke_free else RunConfig()
    updates: dict[str, object] = {}
    if args.model:
        updates["model"] = args.model
    mapping = {
        "steps": "max_steps",
        "hard_max_steps": "hard_max_steps",
        "max_tokens": "max_tokens",
        "hard_max_tokens": "hard_max_tokens",
        "groups": "groups_per_batch",
        "group_size": "group_size",
        "max_completion_tokens": "max_completion_tokens",
        "assumed_prompt_tokens": "assumed_prompt_tokens",
        "sft_steps": "sft_steps",
        "hard_max_sft_steps": "hard_max_sft_steps",
        "effort": "effort",
        "temperature": "temperature",
        "loss": "loss",
        "seed": "seed",
        "eval_fraction": "eval_fraction",
    }
    for arg_name, field in mapping.items():
        value = getattr(args, arg_name)
        if value is not None:
            updates[field] = value
    if getattr(args, "accept_estimated_cost", False):
        updates["accept_estimated_cost"] = True
    if getattr(args, "puzzle_reward", False):
        updates["puzzle_reward"] = True
    if getattr(args, "stockfish", False):
        updates["use_stockfish"] = True
    if getattr(args, "stockfish_path", None):
        updates["stockfish_path"] = args.stockfish_path
    if getattr(args, "stockfish_depth", None) is not None:
        updates["stockfish_depth"] = args.stockfish_depth
    if not updates:
        return cfg
    return replace(cfg, **updates)


def _summary_payload(summary: RunSummary, extra: dict | None = None) -> dict:
    payload = {
        "mode": summary.mode,
        "phase": summary.phase,
        "model": summary.model,
        "api_called": summary.api_called,
        "token_counter": summary.token_counter,
        "stopped_reason": summary.stopped_reason,
        "billed_tokens": summary.billed_tokens,
        "notes": summary.notes,
        "steps": [asdict(step) | {"billed_tokens": step.billed_tokens} for step in summary.steps],
    }
    if extra:
        payload["extra"] = extra
    return payload


def _print(payload: dict) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


def _show_lr(value: float) -> float:
    """Shorten binary float noise (0.000054000000000000005) for the printed JSON."""
    return float(f"{value:.8g}")


def _estimate_payload(cfg: RunConfig, objective: str) -> dict:
    estimate = estimate_run(cfg)
    lr, lr_source = learning_rate(cfg.model, "sft" if objective == "sft" else "rl")
    if objective == "compare":
        sft_lr, sft_source = learning_rate(cfg.model, "sft")
        rl_lr, rl_source = learning_rate(cfg.model, "rl")
        lr_block = {
            "sft": _show_lr(sft_lr),
            "sft_source": sft_source,
            "rl": _show_lr(rl_lr),
            "rl_source": rl_source,
        }
    else:
        lr_block = {"learning_rate": _show_lr(lr), "learning_rate_source": lr_source}
    return {
        "label": estimate.label,
        "model": cfg.model,
        "objective": objective,
        "api_called": False,
        "prefill_tokens": estimate.prefill_tokens,
        "sample_tokens": estimate.sample_tokens,
        "train_tokens": estimate.train_tokens,
        "billed_tokens": estimate.billed_tokens,
        "billed_usd_estimate": estimate.billed_usd,
        "cached_group_usd_estimate": estimate.cached_group_usd,
        "paid_equivalent_model": estimate.paid_equivalent_model,
        "paid_equivalent_usd_estimate": estimate.paid_equivalent_usd,
        "prices_per_million": {
            "prefill": estimate.prefill_per_million,
            "sample": estimate.sample_per_million,
            "train": estimate.train_per_million,
        },
        "within_cost_ceiling": not ceiling_blocks(estimate, cfg),
        "worst_case_usd_estimate": estimate.worst_case_usd,
        "worst_case_tokens": estimate.worst_case_tokens,
        "expected_completion_tokens": cfg.expected_completion_tokens,
        "sft_steps": cfg.sft_steps,
        "cost_ceiling_usd": cfg.cost_ceiling_usd,
        "assumptions": list(estimate.assumptions),
        "caps": {
            "max_steps": cfg.max_steps,
            "hard_max_steps": cfg.hard_max_steps,
            "max_tokens": cfg.max_tokens,
            "hard_max_tokens": cfg.hard_max_tokens,
            "groups_per_batch": cfg.groups_per_batch,
            "group_size": cfg.group_size,
            "max_completion_tokens": cfg.max_completion_tokens,
            "assumed_prompt_tokens": cfg.assumed_prompt_tokens,
            "expected_completion_tokens": cfg.expected_completion_tokens,
            "sft_steps": cfg.sft_steps,
            "effort": cfg.effort,
        },
        **lr_block,
    }


def _load(args: argparse.Namespace, cfg: RunConfig):
    if not args.data or not args.puzzles:
        raise SystemExit("This command needs --data and --puzzles.")
    puzzles, skipped_puzzles = load_puzzles(args.puzzles, cfg.eval_fraction, cfg.seed)
    keys = puzzle_position_keys(puzzles)
    positions, report = load_lichess(
        args.data,
        keys,
        cfg.eval_fraction,
        cfg.seed,
        max_positions=args.max_positions,
    )
    report.puzzles_kept = len(puzzles)
    report.puzzles_skipped = skipped_puzzles
    train, held_out, scored = build_examples(positions, puzzles, cfg.puzzle_reward)
    return train, held_out, scored, report


def _resolved_lr(cfg: RunConfig, objective: str, override: float | None) -> tuple[float, str]:
    if override is not None:
        return override, "command line"
    kind = "sft" if objective == "sft" else "rl"
    return learning_rate(cfg.model, kind)


async def _run_phase(
    phase: str,
    args: argparse.Namespace,
    cfg: RunConfig,
    mode: Mode,
    trainer: Trainer | SftTrainer,
    analyser: StockfishAnalyser | None,
    spent_tokens: int = 0,
) -> dict:
    train, held_out, scored, report = _load(args, cfg)
    if phase == "sft":
        lr, source = _resolved_lr(cfg, "sft", args.learning_rate)
        summary = await run_sft(train, trainer, cfg, lr, spent_tokens=spent_tokens)
    elif phase == "rl":
        lr, source = _resolved_lr(cfg, "rl", args.learning_rate)
        summary = await run_grpo(train, trainer, cfg, lr, analyser, spent_tokens=spent_tokens)
    else:
        raise RuntimeError(phase)
    summary.mode = mode
    summary.api_called = mode == "live"
    summary.notes.append(source)
    summary.notes.append(
        f"loaded lichess kept={report.lichess_kept} excluded_as_puzzle={report.lichess_puzzle_excluded} "
        f"skipped={report.lichess_skipped}; puzzles kept={report.puzzles_kept} skipped={report.puzzles_skipped}; "
        f"train={len(train)} held_out_lichess={len(held_out)} puzzles_for_scoring={len(scored)}"
    )
    return _summary_payload(summary)


async def _open_trainer(cfg: RunConfig, mode: Mode) -> Trainer:
    if mode == "mock":
        return MockTrainer()
    if mode == "live":
        require_api_key()
        return await TinkerTrainer.connect(cfg.model, cfg.lora_rank)
    raise RuntimeError(f"no trainer for mode {mode}")


def cmd_estimate(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    objective = "sft" if args.cmd == "sft" else "rl"
    _print(_estimate_payload(cfg, objective))
    return 0


def cmd_train_like(args: argparse.Namespace, phase: str) -> int:
    cfg = config_from_args(args)
    has_key = False
    try:
        require_api_key()
        has_key = True
    except MissingApiKeyError:
        has_key = False
    mode = decide_mode(has_key, args.spend, args.dry_run, args.mock)
    if mode == "estimate":
        payload = _estimate_payload(cfg, "sft" if phase == "sft" else "rl")
        payload["mode"] = "estimate"
        if has_key and not args.spend and not args.dry_run:
            payload["note"] = "API key is set. No request was sent. Pass --spend to call Tinker."
        else:
            payload["note"] = "No request was sent."
        _print(payload)
        return 0
    if mode == "refuse":
        _print(
            {
                "api_called": False,
                "mode": "refuse",
                "error": "TINKER_API_KEY is not set. No request was sent. "
                "Use --mock to run the loop offline, or --dry-run to print the estimate.",
            }
        )
        return 2
    if mode == "live":
        try:
            require_under_ceiling(estimate_run(cfg), cfg)
        except Exception as exc:
            _print({"api_called": False, "mode": "refuse", "error": str(exc)})
            return 2
    async def once() -> dict:
        trainer = await _open_trainer(cfg, mode)
        analyser = _open_analyser(cfg) if phase == "rl" else None
        try:
            if phase == "rl" and cfg.sft_steps > 0:
                sft_cfg = replace(
                    cfg,
                    max_steps=cfg.sft_steps,
                    hard_max_steps=max(cfg.hard_max_steps, cfg.sft_steps),
                )
                sft_payload = await _run_phase("sft", args, sft_cfg, mode, trainer, None)
                rl_payload = await _run_phase(
                    "rl",
                    args,
                    cfg,
                    mode,
                    trainer,
                    analyser,
                    spent_tokens=int(sft_payload["billed_tokens"]),
                )
                return {
                    "mode": mode,
                    "api_called": mode == "live",
                    "token_counter": rl_payload["token_counter"],
                    "sft_steps": cfg.sft_steps,
                    "note": (
                        "One supervised warm-start on a bare UCI line, then GRPO. "
                        "A sample that never emits the end-of-turn stop is truncated and scores as unparseable, "
                        "even if a move appears inside the unfinished text."
                    ),
                    "sft": sft_payload,
                    "rl": rl_payload,
                }
            return await _run_phase(phase, args, cfg, mode, trainer, analyser)
        finally:
            if analyser is not None:
                analyser.close()

    _print(asyncio.run(once()))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    has_key = False
    try:
        require_api_key()
        has_key = True
    except MissingApiKeyError:
        has_key = False
    mode = decide_mode(has_key, args.spend, args.dry_run, args.mock)
    if mode in {"estimate", "refuse"}:
        payload = _estimate_payload(cfg, "compare")
        payload["mode"] = mode
        payload["api_called"] = False
        if mode == "refuse":
            payload["error"] = "TINKER_API_KEY is not set. No request was sent."
            _print(payload)
            return 2
        payload["note"] = "No request was sent. Pass --mock to compare SFT and RL offline."
        _print(payload)
        return 0
    if mode == "live":
        try:
            require_under_ceiling(estimate_run(cfg), cfg)
        except Exception as exc:
            _print({"api_called": False, "mode": "refuse", "error": str(exc)})
            return 2

    async def both() -> dict:
        trainer = await _open_trainer(cfg, mode)
        analyser = _open_analyser(cfg)
        try:
            sft_payload = await _run_phase("sft", args, cfg, mode, trainer, None)
            rl_payload = await _run_phase("rl", args, cfg, mode, trainer, analyser)
        finally:
            if analyser is not None:
                analyser.close()
        return {
            "api_called": mode == "live",
            "mode": mode,
            "note": (
                "Mock compare does not change the sampler between SFT and RL. "
                "It checks that both phases run on one trainer. It is not a chess-strength result."
                if mode == "mock"
                else "Live compare uses one LoRA client for SFT and then RL. "
                "Dollar figures elsewhere in this tool are still estimates."
            ),
            "sft": sft_payload,
            "rl": rl_payload,
        }

    _print(asyncio.run(both()))
    return 0


def _open_analyser(cfg: RunConfig) -> StockfishAnalyser | None:
    if not cfg.use_stockfish:
        return None
    return StockfishAnalyser(cfg.stockfish_path, cfg.stockfish_depth)


def cmd_eval(args: argparse.Namespace) -> int:
    cfg = config_from_args(args)
    if not args.puzzles or not args.predictions:
        raise SystemExit("eval needs --puzzles and --predictions (JSONL with fen and text).")
    puzzles, skipped = load_puzzles(args.puzzles, cfg.eval_fraction, cfg.seed)
    by_fen = _read_predictions(args.predictions)

    def policy(board):
        return by_fen.get(board.fen())

    lichess_report = None
    if args.data:
        keys = puzzle_position_keys(puzzles)
        positions, report = load_lichess(args.data, keys, cfg.eval_fraction, cfg.seed, args.max_positions)
        _train, held_out, scored = build_examples(positions, puzzles, cfg.puzzle_reward)
        del _train
        lichess_report = score_policy_on_examples(held_out, policy)
        lichess_report["load"] = {
            "kept": report.lichess_kept,
            "excluded_as_puzzle": report.lichess_puzzle_excluded,
        }
    elif cfg.puzzle_reward:
        scored = [puzzle for puzzle in puzzles if puzzle.split == "eval"]
    else:
        scored = list(puzzles)
    payload = {
        "api_called": False,
        "mode": "offline-predictions",
        "puzzles_skipped": skipped,
        "puzzle_reward_training_assumed": cfg.puzzle_reward,
        "puzzles_scored": len(scored),
        "puzzle": puzzle_accuracy(scored, policy),
        "held_out_lichess": lichess_report,
    }
    _print(payload)
    return 0


def _read_predictions(path: str) -> dict[str, str]:
    found: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            found[str(row["fen"])] = str(row["text"])
    return found


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm_rl")
    sub = parser.add_subparsers(dest="cmd", required=True)

    estimate = sub.add_parser("estimate", help="Print a token and dollar estimate. Does not call Tinker.")
    _add_common(estimate)

    for name, help_text in (
        ("train", "GRPO loop. Live only with --spend."),
        ("sft", "Supervised warm-start on best moves. Live only with --spend."),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_common(command)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--mock", action="store_true", help="Run the loop on the local mock trainer.")
        command.add_argument("--spend", action="store_true", help="Allow a live Tinker call within the caps.")
        command.add_argument("--stockfish", action="store_true", help="Score legal moves with a local Stockfish binary.")
        command.add_argument("--stockfish-path", default=None)
        command.add_argument("--stockfish-depth", type=int, default=None)

    compare = sub.add_parser("compare", help="Run SFT, then RL, and print both summaries.")
    _add_common(compare)
    compare.add_argument("--dry-run", action="store_true")
    compare.add_argument("--mock", action="store_true")
    compare.add_argument("--spend", action="store_true")
    compare.add_argument("--stockfish", action="store_true")
    compare.add_argument("--stockfish-path", default=None)
    compare.add_argument("--stockfish-depth", type=int, default=None)

    eval_cmd = sub.add_parser("eval", help="Score a JSONL file of replies. Does not call Tinker.")
    _add_common(eval_cmd)
    eval_cmd.add_argument("--predictions", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "estimate":
            return cmd_estimate(args)
        if args.cmd == "train":
            return cmd_train_like(args, "rl")
        if args.cmd == "sft":
            return cmd_train_like(args, "sft")
        if args.cmd == "compare":
            return cmd_compare(args)
        if args.cmd == "eval":
            return cmd_eval(args)
    except (CapError, MissingApiKeyError) as exc:
        _print({"api_called": False, "error": str(exc)})
        return 2
    raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
