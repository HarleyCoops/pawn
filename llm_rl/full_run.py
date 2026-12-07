"""Full Inkling chess run on Tinker: baseline eval, SFT warm start, GRPO, final eval.

Run detached:

    nohup python -m llm_rl.full_run --run-dir runs/small-full > runs/small-full.out 2>&1 &

Everything logged is measured: token counts are counted from the token ids
sent to and returned by Tinker, and chess metrics come from the Stockfish
tables built by ``llm_rl.realdata``. The only dollar figure is the runaway
backstop, which multiplies measured tokens by the published rate card and
stops the run if it passes ``--max-usd``. Re-running the same command with
``--resume`` continues from the last saved Tinker state.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import chess

from llm_rl.advantages import group_advantages, is_degenerate
from llm_rl.chess_scoring import CP_CLAMP, RewardSpec, puzzle_move_ok, score
from llm_rl.datums import build_rl_datum, shift_supervised
from llm_rl.prompts import parse_model_move, user_prompt
from llm_rl.realdata import RATING_BINS
from llm_rl.records import RenderedPrompt
from llm_rl.tinker_client import (
    TinkerSampler,
    _as_floats,
    datum_to_sdk,
    require_api_key,
    tokens_of_model_input,
)


@dataclass
class FullRunConfig:
    model: str = "thinkingmachines/Inkling-2-Small"
    lora_rank: int = 32
    effort: float = 0.0
    max_completion_tokens: int = 32
    eval_max_tokens: int = 1024  # same limit for baseline and trained evals, so thinking is not cut short
    sft_positions: int = 5000
    sft_batch: int = 64
    sft_epochs: int = 1
    sft_lr: float | None = None  # None -> tinker_cookbook get_lr(model)
    rl_steps: int = 300
    rl_batch_positions: int = 32
    group_size: int = 8
    rl_lr: float | None = None  # None -> 0.1 * get_lr(model)
    temperature: float = 1.0
    eval_every: int = 25
    max_usd: float = 100.0
    max_total_tokens: int | None = None
    seed: int = 7
    eval_concurrency: int = 64
    skip_sft: bool = False


@dataclass
class Tokens:
    prefill: int = 0
    sample: int = 0
    train: int = 0

    def add(self, other: "Tokens") -> None:
        self.prefill += other.prefill
        self.sample += other.sample
        self.train += other.train

    @property
    def total(self) -> int:
        return self.prefill + self.sample + self.train


class BackstopTripped(RuntimeError):
    pass


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


async def retry(label: str, fn, attempts: int = 6, log=None):
    delay = 5.0
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except (KeyboardInterrupt, BackstopTripped):
            raise
        except Exception as exc:  # network / server hiccups
            if attempt == attempts:
                raise
            if log:
                log(f"retry {label} attempt {attempt}: {type(exc).__name__}: {str(exc)[:300]}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 120)


class Runner:
    def __init__(self, cfg: FullRunConfig, run_dir: Path, data_dir: Path) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.data_dir = data_dir
        self.tokens = Tokens()
        self.state_path = run_dir / "state.json"
        self.state: dict[str, Any] = {}
        self.spec = RewardSpec()
        self.t0 = time.time()

    # ---- logging / state --------------------------------------------------
    def log(self, message: str) -> None:
        line = f"[{now()}] {message}"
        print(line, flush=True)
        with (self.run_dir / "run.log").open("a") as handle:
            handle.write(line + "\n")

    def metric(self, record: dict) -> None:
        record = {"time": now(), "tokens_total": self.tokens.total, **record}
        with (self.run_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    def save_state(self) -> None:
        self.state["tokens"] = asdict(self.tokens)
        self.state["wall_seconds"] = self.state.get("wall_seconds_before", 0.0) + (time.time() - self.t0)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    def rate_card_usd(self) -> float:
        from llm_rl.pricing import model_price

        price = model_price(self.cfg.model)
        return (
            self.tokens.prefill * price.prefill_per_million
            + self.tokens.sample * price.sample_per_million
            + self.tokens.train * price.train_per_million
        ) / 1e6

    def check_backstop(self) -> None:
        usd = self.rate_card_usd()
        if usd >= self.cfg.max_usd:
            raise BackstopTripped(f"rate-card cost of measured tokens ${usd:.2f} >= backstop ${self.cfg.max_usd}")
        if self.cfg.max_total_tokens is not None and self.tokens.total >= self.cfg.max_total_tokens:
            raise BackstopTripped(f"measured tokens {self.tokens.total} >= cap {self.cfg.max_total_tokens}")

    # ---- Tinker setup -----------------------------------------------------
    async def connect(self) -> None:
        require_api_key()
        import tinker
        from tinker_cookbook import model_info
        from tinker_cookbook.hyperparam_utils import get_lr
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.sdk = tinker
        self.service = tinker.ServiceClient()
        tokenizer = get_tokenizer(self.cfg.model)
        self.renderer = get_renderer(model_info.get_recommended_renderer_name(self.cfg.model), tokenizer)
        base_lr = float(get_lr(self.cfg.model))
        self.sft_lr = self.cfg.sft_lr if self.cfg.sft_lr is not None else base_lr
        self.rl_lr = self.cfg.rl_lr if self.cfg.rl_lr is not None else 0.1 * base_lr

    def render(self, board: chess.Board) -> RenderedPrompt:
        text = user_prompt(board)
        model_input = self.renderer.build_generation_prompt([{"role": "user", "content": text}], effort=self.cfg.effort)
        return RenderedPrompt(text=text, token_ids=tokens_of_model_input(model_input), model_input=model_input)

    async def open_training_client(self) -> Any:
        resume = self.state.get("latest_state_path")
        if resume:
            self.log(f"loading training state {resume}")
            return await retry("load_state", lambda: self.service.create_training_client_from_state_with_optimizer(resume), log=self.log)
        return await retry(
            "create_lora",
            lambda: self.service.create_lora_training_client(base_model=self.cfg.model, rank=self.cfg.lora_rank, seed=self.cfg.seed),
            log=self.log,
        )

    async def checkpoint(self, tc: Any, name: str, sampler: bool, state: bool) -> dict:
        out: dict[str, str] = {}
        if sampler:
            res = await retry(f"save_sampler {name}", lambda: self._await(tc.save_weights_for_sampler(name)), log=self.log)
            out["sampler_path"] = res.path
        if state:
            res = await retry(f"save_state {name}", lambda: self._await(tc.save_state(name)), log=self.log)
            out["state_path"] = res.path
            self.state["latest_state_path"] = res.path
        self.state.setdefault("checkpoints", {})[name] = {**self.state.get("checkpoints", {}).get(name, {}), **out}
        self.save_state()
        self.log(f"checkpoint {name}: {out}")
        return out

    @staticmethod
    async def _await(future: Any) -> Any:
        return await future

    async def train_step(self, tc: Any, datums: list, loss: str, lr: float) -> Any:
        """Submit forward_backward and optim_step back to back, then wait for both (one clock cycle)."""
        fb_future = tc.forward_backward(datums, loss)
        opt_future = tc.optim_step(self.sdk.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
        result = await fb_future
        await opt_future
        return result

    # ---- evaluation -------------------------------------------------------
    async def evaluate(self, sampling_client: Any, records: list[dict], label: str) -> dict:
        sampler = TinkerSampler(sampling_client, self.renderer, self.sdk, newline_stop=False)
        sem = asyncio.Semaphore(self.cfg.eval_concurrency)
        eval_tokens = Tokens()

        async def ask(board: chess.Board) -> tuple[str, bool]:
            prompt = self.render(board)
            async with sem:
                comps = await retry("eval sample", lambda: sampler.sample(prompt, 1, self.cfg.eval_max_tokens, 0.0), log=self.log)
            eval_tokens.prefill += len(prompt.token_ids)
            eval_tokens.sample += len(comps[0].token_ids)
            return comps[0].text, comps[0].truncated

        async def one(record: dict) -> dict:
            board = chess.Board(record["fen"])
            text, truncated = await ask(board)
            first = score(board, text, truncated, record["sf_cp"], self.spec)
            row = {
                "status": first.status,
                "legal": first.status == "legal",
                "best": first.best,
                "cpl": first.cpl,
                "rating_bin": record.get("rating_bin"),
                "reply": text[:40],
            }
            solution = record.get("solution")
            if solution:
                row["first_move_solved"] = bool(first.uci) and puzzle_move_ok(board, first.uci, solution[0], len(solution) == 1)
                solved = False
                if row["first_move_solved"]:
                    work = board.copy(stack=False)
                    uci = first.uci
                    index = 0
                    solved = True
                    while True:
                        mover = chess.Move.from_uci(uci)
                        work.push(mover)
                        if work.is_checkmate() or index + 1 >= len(solution):
                            break
                        work.push(chess.Move.from_uci(solution[index + 1]))
                        index += 2
                        if index >= len(solution):
                            break
                        text, truncated = await ask(work)
                        parsed = None if truncated else parse_model_move(work, text)
                        if parsed is None or parsed.status != "legal" or parsed.uci is None:
                            solved = False
                            break
                        if not puzzle_move_ok(work, parsed.uci, solution[index], index == len(solution) - 1):
                            solved = False
                            break
                        uci = parsed.uci
                row["full_solved"] = solved
            return row

        start = time.time()
        rows = await asyncio.gather(*(one(record) for record in records))
        self.tokens.add(eval_tokens)
        n = len(rows)
        legal_cpl = [row["cpl"] for row in rows if row["cpl"] is not None]
        summary: dict[str, Any] = {
            "label": label,
            "n": n,
            "legal_rate": sum(row["legal"] for row in rows) / n,
            "best_move_rate": sum(row["best"] for row in rows) / n,
            "truncated_rate": sum(row["status"] == "truncated" for row in rows) / n,
            "mean_cpl_legal_moves": (sum(legal_cpl) / len(legal_cpl)) if legal_cpl else None,
            "mean_cpl_illegal_as_1000": sum((row["cpl"] if row["cpl"] is not None else CP_CLAMP) for row in rows) / n,
            "eval_tokens": asdict(eval_tokens),
            "eval_seconds": round(time.time() - start, 1),
        }
        if any("full_solved" in row for row in rows):
            puzzles = [row for row in rows if "full_solved" in row]
            summary["puzzle_first_move_rate"] = sum(row["first_move_solved"] for row in puzzles) / len(puzzles)
            summary["puzzle_full_solve_rate"] = sum(row["full_solved"] for row in puzzles) / len(puzzles)
            by_bin = {}
            for index, (low, high) in enumerate(RATING_BINS):
                part = [row for row in puzzles if row["rating_bin"] == index]
                if part:
                    by_bin[f"{low}-{high if high < 10000 else '+'}"] = {
                        "n": len(part),
                        "full_solve_rate": sum(row["full_solved"] for row in part) / len(part),
                        "first_move_rate": sum(row["first_move_solved"] for row in part) / len(part),
                        "best_move_rate": sum(row["best"] for row in part) / len(part),
                    }
            summary["by_rating"] = by_bin
        self.log(
            f"EVAL {label}: n={n} legal={summary['legal_rate']:.3f} best={summary['best_move_rate']:.3f} "
            f"cpl_legal={summary['mean_cpl_legal_moves']} full_solve={summary.get('puzzle_full_solve_rate')} "
            f"first_move={summary.get('puzzle_first_move_rate')} trunc={summary['truncated_rate']:.3f}"
        )
        (self.run_dir / "evals").mkdir(exist_ok=True)
        (self.run_dir / "evals" / f"{label}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
        self.metric({"kind": "eval", **summary})
        return summary

    # ---- stages -----------------------------------------------------------
    async def baseline(self, val: list[dict], test: list[dict]) -> None:
        if self.state.get("baseline_done"):
            return
        self.log(f"baseline: untrained {self.cfg.model}")
        sc = await retry("base sampler", lambda: self.service.create_sampling_client(base_model=self.cfg.model), log=self.log)
        self.state["baseline_test"] = await self.evaluate(sc, test, "baseline_test")
        self.state["baseline_val"] = await self.evaluate(sc, val, "baseline_val")
        self.state["baseline_done"] = True
        self.save_state()

    async def sft(self, tc: Any, records: list[dict], val: list[dict]) -> None:
        if self.state.get("sft_done") or self.cfg.skip_sft:
            return
        rng = random.Random(self.cfg.seed)
        pairs = [(r["fen"], r["sf_best"][0]) for r in records]
        steps_per_epoch = math.ceil(len(pairs) / self.cfg.sft_batch)
        total = steps_per_epoch * self.cfg.sft_epochs
        start_step = self.state.get("sft_step", 0)
        order = []
        for _ in range(self.cfg.sft_epochs):
            epoch = list(range(len(pairs)))
            rng.shuffle(epoch)
            order.extend(epoch)
        self.log(f"SFT: {len(pairs)} Stockfish best moves, {total} steps of {self.cfg.sft_batch}, lr {self.sft_lr:g} linear decay to 10%")
        for step in range(start_step, total):
            self.check_backstop()
            idx = order[step * self.cfg.sft_batch : (step + 1) * self.cfg.sft_batch]
            datums, n_target, step_tokens = [], 0.0, 0
            for i in idx:
                fen, move = pairs[i]
                messages = [{"role": "user", "content": user_prompt(chess.Board(fen))}, {"role": "assistant", "content": move}]
                model_input, weights = self.renderer.build_supervised_example(messages, effort=self.cfg.effort)
                ids = tokens_of_model_input(model_input)
                w = _as_floats(weights)
                datums.append(datum_to_sdk(shift_supervised(ids, w), self.sdk, "cross_entropy"))
                n_target += sum(w[1:])
                step_tokens += len(ids)
            lr = self.sft_lr * (1.0 - 0.9 * step / max(1, total - 1))
            result = await retry("sft train step", lambda: self.train_step(tc, datums, "cross_entropy", lr), log=self.log)
            self.tokens.train += step_tokens
            nll = float(result.metrics.get("loss:sum", float("nan"))) / max(1.0, n_target)
            self.metric({"kind": "sft", "step": step, "lr": lr, "nll_per_target_token": nll, "train_tokens": step_tokens})
            if step % 10 == 0 or step == total - 1:
                self.log(f"SFT step {step + 1}/{total} nll/token {nll:.4f} lr {lr:.3g} tokens {self.tokens.total}")
            self.state["sft_step"] = step + 1
            if (step + 1) % 25 == 0 and step + 1 < total:
                await self.checkpoint(tc, f"sft-{step + 1:04d}", sampler=False, state=True)
        ck = await self.checkpoint(tc, "sft-final", sampler=True, state=True)
        sc = await retry("sft sampler", lambda: self.service.create_sampling_client(model_path=ck["sampler_path"]), log=self.log)
        summary = await self.evaluate(sc, val, "val_sft-final")
        self.state.setdefault("val_curve", []).append({"checkpoint": "sft-final", "rl_step": 0, **summary})
        self.state["sft_done"] = True
        self.save_state()

    async def rl(self, tc: Any, records: list[dict], val: list[dict]) -> None:
        cfg = self.cfg
        rng = random.Random(cfg.seed + 1)
        order = list(range(len(records)))
        rng.shuffle(order)
        start = self.state.get("rl_step", 0)
        self.log(
            f"RL: {cfg.rl_steps} steps x {cfg.rl_batch_positions} positions x group {cfg.group_size}, "
            f"lr {self.rl_lr:g}, temperature {cfg.temperature}, importance_sampling"
        )
        sem = asyncio.Semaphore(cfg.eval_concurrency)
        for step in range(start, cfg.rl_steps):
            self.check_backstop()
            t_step = time.time()
            batch = [records[order[(step * cfg.rl_batch_positions + k) % len(order)]] for k in range(cfg.rl_batch_positions)]
            sc = await retry("rl sampler", lambda: tc.save_weights_and_get_sampling_client(), log=self.log)
            sampler = TinkerSampler(sc, self.renderer, self.sdk)

            async def group(record: dict):
                board = chess.Board(record["fen"])
                prompt = self.render(board)
                async with sem:
                    comps = await retry("rl sample", lambda: sampler.sample(prompt, cfg.group_size, cfg.max_completion_tokens, cfg.temperature), log=self.log)
                return record, board, prompt, comps

            groups = await asyncio.gather(*(group(r) for r in batch))
            step_tokens = Tokens()
            rewards, legal, best, cpls, trunc = [], 0, 0, [], 0
            datums, degenerate = [], 0
            for record, board, prompt, comps in groups:
                scored = [score(board, c.text, c.truncated, record["sf_cp"], self.spec) for c in comps]
                step_tokens.prefill += len(prompt.token_ids) * len(comps)
                step_tokens.sample += sum(len(c.token_ids) for c in comps)
                group_r = [s.reward for s in scored]
                rewards.extend(group_r)
                legal += sum(s.status == "legal" for s in scored)
                best += sum(s.best for s in scored)
                trunc += sum(s.status == "truncated" for s in scored)
                cpls.extend(s.cpl for s in scored if s.cpl is not None)
                adv = group_advantages(group_r)
                if is_degenerate(adv):
                    degenerate += 1
                    continue
                for comp, a in zip(comps, adv):
                    d = build_rl_datum(prompt.token_ids, comp.token_ids, comp.logprobs, a)
                    if d is None:
                        continue
                    datums.append(datum_to_sdk(d, self.sdk, "importance_sampling"))
                    step_tokens.train += len(prompt.token_ids) + len(comp.token_ids)
            if datums:
                await retry("rl train step", lambda: self.train_step(tc, datums, "importance_sampling", self.rl_lr), log=self.log)
            self.tokens.add(step_tokens)
            n = len(rewards)
            rec = {
                "kind": "rl",
                "step": step + 1,
                "mean_reward": sum(rewards) / n,
                "legal_rate": legal / n,
                "best_move_rate": best / n,
                "mean_cpl_legal_samples": (sum(cpls) / len(cpls)) if cpls else None,
                "truncated_rate": trunc / n,
                "n_samples": n,
                "n_groups": len(groups),
                "n_degenerate_groups": degenerate,
                "n_datums": len(datums),
                "step_tokens": asdict(step_tokens),
                "step_seconds": round(time.time() - t_step, 1),
            }
            self.metric(rec)
            self.state["rl_step"] = step + 1
            self.log(
                f"RL step {step + 1}/{cfg.rl_steps} reward {rec['mean_reward']:.3f} legal {rec['legal_rate']:.3f} "
                f"best {rec['best_move_rate']:.3f} cpl {rec['mean_cpl_legal_samples'] if cpls else None} "
                f"degenerate {degenerate}/{len(groups)} trunc {rec['truncated_rate']:.3f} "
                f"{rec['step_seconds']}s tokens {self.tokens.total}"
            )
            if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.rl_steps:
                name = f"rl-{step + 1:04d}"
                ck = await self.checkpoint(tc, name, sampler=True, state=True)
                sc_eval = await retry("eval sampler", lambda: self.service.create_sampling_client(model_path=ck["sampler_path"]), log=self.log)
                summary = await self.evaluate(sc_eval, val, f"val_{name}")
                self.state.setdefault("val_curve", []).append({"checkpoint": name, "rl_step": step + 1, **summary})
            self.save_state()

    async def final(self, test: list[dict]) -> None:
        curve = self.state.get("val_curve", [])
        if not curve:
            return
        best = max(curve, key=lambda row: (row.get("puzzle_full_solve_rate") or 0.0, -(row.get("mean_cpl_illegal_as_1000") or 1e9)))
        name = best["checkpoint"]
        path = self.state["checkpoints"][name]["sampler_path"]
        self.log(f"final: best validation checkpoint {name} ({path})")
        sc = await retry("final sampler", lambda: self.service.create_sampling_client(model_path=path), log=self.log)
        self.state["final_checkpoint"] = {"name": name, "sampler_path": path}
        self.state["final_test"] = await self.evaluate(sc, test, f"final_test_{name}")
        self.state["final_done"] = True
        self.save_state()

    async def run(self) -> int:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            self.tokens = Tokens(**self.state.get("tokens", {}))
            self.state["wall_seconds_before"] = self.state.get("wall_seconds", 0.0)
        self.state["config"] = asdict(self.cfg)
        await self.connect()
        self.state["sft_lr"], self.state["rl_lr"] = self.sft_lr, self.rl_lr
        self.log(f"start: config {json.dumps(asdict(self.cfg))} sft_lr {self.sft_lr:g} rl_lr {self.rl_lr:g}")
        train = load_jsonl(self.data_dir / "train.jsonl")
        val = load_jsonl(self.data_dir / "val.jsonl")
        test = load_jsonl(self.data_dir / "test.jsonl")
        train.sort(key=lambda r: r["fen"])
        random.Random(self.cfg.seed).shuffle(train)
        sft_records = train[: self.cfg.sft_positions]
        rl_records = train[self.cfg.sft_positions :] or train
        self.log(f"data: train {len(train)} (sft {len(sft_records)}, rl {len(rl_records)}), val {len(val)}, test {len(test)}")
        try:
            await self.baseline(val, test)
            tc = await self.open_training_client()
            await self.sft(tc, sft_records, val)
            await self.rl(tc, rl_records, val)
            await self.final(test)
        except BackstopTripped as exc:
            self.state["stopped"] = f"backstop: {exc}"
            self.save_state()
            self.log(f"STOPPED by backstop: {exc}")
            return 3
        self.state["finished"] = True
        self.save_state()
        self.log(f"done. measured tokens {asdict(self.tokens)} total {self.tokens.total}")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_rl.full_run")
    parser.add_argument("--run-dir", default="runs/small-full")
    parser.add_argument("--data-dir", default="data")
    for f in FullRunConfig.__dataclass_fields__.values():
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool",):
            parser.add_argument(flag, action="store_true", default=None)
        elif f.type in ("int", "int | None"):
            parser.add_argument(flag, type=int, default=None)
        elif f.type in ("float", "float | None"):
            parser.add_argument(flag, type=float, default=None)
        else:
            parser.add_argument(flag, default=None)
    args = parser.parse_args(argv)
    cfg = FullRunConfig()
    for name in FullRunConfig.__dataclass_fields__:
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if "Inkling-2-Small" not in cfg.model or ":free" in cfg.model:
        print("refusing: this driver is for thinkingmachines/Inkling-2-Small", file=sys.stderr)
        return 2
    return asyncio.run(Runner(cfg, Path(args.run_dir), Path(args.data_dir)).run())


if __name__ == "__main__":
    sys.exit(main())
