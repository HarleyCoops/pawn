"""Train Pawn on preprocessed Stockfish evaluations.

    uv run train.py --name pawn1m_180m --positions 180000000

PyTorch, with the MLX recipe: Muon (lr 0.02) on block weight matrices, AdamW
(lr 3e-3, no moment bias correction) on everything else, bfloat16 blocks and
template bank, float32 embeddings and heads, 500-step warmup, constant lr,
linear decay over the final 25%. Loss is move cross-entropy plus 0.5 times
the value loss. Pass --synthetic N to smoke-train without the Lichess shards.
"""

import argparse
import glob
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from pawn.engine import Engine, puzzle_accuracy
from pawn.model import Config, Pawn, count_params, save
from pawn.optim import AdamW, Muon, pawn_schedule, uses_muon
from pawn.torch_model import FP32Master, default_device

PAD = 65535


def load_split(paths):
    """Fills preallocated arrays shard by shard so peak memory stays near the final size."""
    sizes = []
    for p in paths:
        with np.load(p) as z:
            sizes.append(len(z["value"]))
    with np.load(paths[0]) as z:
        out = {k: np.empty((sum(sizes),) + z[k].shape[1:], z[k].dtype) for k in z.files}
    pos = 0
    for p, n in zip(paths, sizes):
        with np.load(p) as z:
            for k in out:
                out[k][pos : pos + n] = z[k]
        pos += n
    out["pol_idx"][out["pol_idx"] == PAD] = 0
    return out


def synthetic_split(n: int, seed: int = 0, val_frac: float = 0.1):
    """Random boards and soft targets, with the same arrays as a prepared shard."""
    rng = np.random.default_rng(seed)
    boards = rng.integers(0, 13, size=(n, 64), dtype=np.uint8)
    aux = np.stack([rng.integers(0, 16, size=n), rng.integers(0, 9, size=n)], axis=1).astype(np.uint8)
    pol_idx = rng.integers(0, 4096, size=(n, 5), dtype=np.uint16)
    raw = rng.random((n, 5), dtype=np.float32)
    pol_p = (raw / raw.sum(axis=1, keepdims=True)).astype(np.float16)
    value = rng.random(n, dtype=np.float32).astype(np.float16)
    n_val = max(1, int(n * val_frac))
    data = {"boards": boards, "aux": aux, "pol_idx": pol_idx, "pol_p": pol_p, "value": value}
    val = {k: v[:n_val] for k, v in data.items()}
    train = {k: v[n_val:] for k, v in data.items()}
    return train, val


def batch(data, idx, device):
    return (
        torch.from_numpy(np.ascontiguousarray(data["boards"][idx]).astype(np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(data["aux"][idx]).astype(np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(data["pol_idx"][idx]).astype(np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(data["pol_p"][idx]).astype(np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(data["value"][idx]).astype(np.float32)).to(device),
    )


def losses(model, boards, aux, pol_idx, pol_p, value):
    pol, v = model(boards, aux)
    pol = pol.float()
    v = v.float()
    logp = pol - torch.logsumexp(pol, dim=-1, keepdim=True)
    pl = -(logp.gather(-1, pol_idx) * pol_p).sum(-1).mean()
    vl = F.binary_cross_entropy_with_logits(v, value)
    acc = (pol.argmax(dim=-1) == pol_idx[:, 0]).float().mean()
    return pl, vl, acc


class Trainer:
    """One optimizer step on fp32 master weights, with the bfloat16 forward split."""

    def __init__(self, model: Pawn, muon_lr, adam_lr, value_weight: float = 0.5):
        self.model = model
        self.master = FP32Master(model)
        self.muon = Muon(muon_lr, weight_decay=0.0)
        self.adam = AdamW(adam_lr, weight_decay=0.0)
        self.value_weight = value_weight
        self.model.train()

    def step(self, boards, aux, pol_idx, pol_p, value):
        self.model.zero_grad(set_to_none=True)
        pl, vl, acc = losses(self.model, boards, aux, pol_idx, pol_p, value)
        (pl + self.value_weight * vl).backward()
        stats = (pl.detach().item(), vl.detach().item(), acc.detach().item())
        grads = self.master.grads()
        muon_names = [name for name in grads if uses_muon(name, self.master.params[name].ndim)]
        adam_names = [name for name in grads if name not in set(muon_names)]
        self.muon.step({name: self.master.params[name] for name in muon_names}, {name: grads[name] for name in muon_names})
        self.adam.step({name: self.master.params[name] for name in adam_names}, {name: grads[name] for name in adam_names})
        self.master.push()
        self.model.zero_grad(set_to_none=True)
        return stats

    @torch.no_grad()
    def evaluate(self, data, batch_size: int = 2048):
        self.model.eval()
        tot = np.zeros(3)
        n = 0
        device = self.model.device
        n_val = len(data["value"])
        for i in range(0, n_val, batch_size):
            k = min(batch_size, n_val - i)
            pl, vl, acc = losses(self.model, *batch(data, np.arange(i, i + k), device))
            tot += np.array([pl.item(), vl.item(), acc.item()]) * k
            n += k
        self.model.train()
        return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pawn1m")
    ap.add_argument("--data", default="data/evals")
    ap.add_argument("--positions", type=int, default=180_000_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--no-puzzles", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0, help="train on N random positions instead of shards")
    ap.add_argument("--device", default=None, help="cuda, cpu, or mps; default picks CUDA, then MPS, then CPU")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    cfg = Config(dim=args.dim, layers=args.layers, heads=args.heads, gab=not args.no_gab)
    model = Pawn(cfg).to(device)
    n_params = count_params(model)
    print(f"{args.name}: {n_params:,} params {asdict(cfg)} device {device} threads {torch.get_num_threads()}", flush=True)

    if args.synthetic:
        train, val = synthetic_split(args.synthetic)
        n_shards = 0
    else:
        shards = sorted(glob.glob(os.path.join(args.data, "train_*.npz")))
        if not shards:
            raise SystemExit(f"no shards at {args.data}/train_*.npz (or pass --synthetic N)")
        train = load_split(shards)
        val = load_split([os.path.join(args.data, "val.npz")])
        n_shards = len(shards)
    n_train = len(train["value"])
    print(f"train {n_train:,} positions from {n_shards} shards, val {len(val['value']):,}", flush=True)

    steps = args.positions // args.batch
    if steps < 1:
        raise SystemExit("positions // batch is 0; increase --positions or lower --batch")
    muon_lr = pawn_schedule(args.muon_lr, steps, args.warmup, args.decay_frac)
    adam_lr = pawn_schedule(args.adam_lr, steps, args.warmup, args.decay_frac)
    trainer = Trainer(model, muon_lr, adam_lr, args.value_weight)

    os.makedirs("checkpoints", exist_ok=True)
    log = open(f"checkpoints/{args.name}.log.jsonl", "a")
    rng = np.random.default_rng(0)
    perm = rng.permutation(n_train)
    pos = 0
    t0 = time.time()
    run = np.zeros(3)
    r = run
    best_val = float("inf")
    log_every = args.log_every if steps >= args.log_every else max(1, steps // 5)
    for it in range(1, steps + 1):
        if pos + args.batch > n_train:
            perm = rng.permutation(n_train)
            pos = 0
        idx = np.sort(perm[pos : pos + args.batch])
        pos += args.batch
        out = trainer.step(*batch(train, idx, device))
        run += np.array(out)
        if it % log_every == 0:
            el = time.time() - t0
            r = run / log_every
            run[:] = 0
            print(
                f"step {it}/{steps} pol {r[0]:.3f} val {r[1]:.4f} acc {r[2]:.3f} "
                f"muon_lr {trainer.muon.last_lr:.6f} {it * args.batch / el:.0f} pos/s "
                f"eta {(steps - it) * el / it / 60:.0f}m",
                flush=True,
            )
        if it % args.eval_every == 0 or it == steps:
            pl, vl, acc = trainer.evaluate(val)
            rec = {
                "step": it,
                "seen": it * args.batch,
                "val_pol": float(pl),
                "val_value": float(vl),
                "val_acc": float(acc),
                "train": list(r),
                "device": str(device),
            }
            if pl < best_val:
                best_val = pl
                save(model, f"checkpoints/{args.name}_best")
            if not args.no_puzzles and (it % args.puzzles_every == 0 or it == steps):
                save(model, f"checkpoints/{args.name}")
                limit = None if it == steps else 1000
                model.eval()
                rec["puzzles"], rec["puzzle_bands"] = puzzle_accuracy(Engine(model), limit=limit)
                model.train()
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    save(model, f"checkpoints/{args.name}")
    log.close()


if __name__ == "__main__":
    main()
