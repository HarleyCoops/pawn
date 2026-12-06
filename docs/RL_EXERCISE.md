# Reinforcement learning with Pawn

Pawn is a small chess net. It looks at the current position and, in one pass, scores every from-square / to-square move and guesses who is winning. The original training recipe never plays a game. This directory is a second recipe that does play games, and that updates the net from the result.

You can do the exercises here with only Python, PyTorch, and `python-chess`. Stockfish is needed for the later ones. The original supervised trainer (`train.py` in the repository root) is unchanged. It still needs the MLX stack on a Mac.

## Two ways to train the same kind of net

**Supervised training** is what `train.py` does. For each position from the Lichess evaluation dump, Stockfish has already written down a few good moves and a win probability. The net is nudged so that its move scores match that distribution (a soft cross-entropy) and its value head matches that win probability. The net is copying a teacher. It does not find out whether those moves win games.

**Reinforcement learning** is what `python -m rl.train` does. The net plays moves. At the end of a step it receives a number called the reward. Moves that showed up in higher-reward games get a higher probability next time. Moves that showed up in lower-reward games get a lower probability. Nobody hands the net the right move. The only teacher is the score.

The supervised net is the baseline you compare against. The RL stage is meant to start from that net and keep training it. Until the PyTorch port of Pawn is merged, the loop starts from a tiny stand-in net called `ReferencePolicy` (about 4,353 parameters). The real Pawn checkpoint is about 942,057 parameters. Wiring that checkpoint in is the last section of this document.

## Words, in the order you will meet them

A **class** is a bundle of data and functions. `ChessEnv` is a class. Calling `ChessEnv(...)` builds one game, an **object**.

A **function** is a named block of code you call with arguments. `step_reward(...)` is a function. It takes the current score of a position and returns one number.

A **tensor** is a block of numbers that PyTorch can differentiate. The policy's move scores are a tensor of shape `(batch, 4096)`: one row per position, 4096 possible from-to squares. Illegal moves are set to a large negative number so they get no probability.

The **policy** is the distribution over legal moves. Sampling from it picks the move that is played. The **value** is the net's guess of how good the position is for the side about to move, on a scale where a win is +1, a draw is 0, and a loss is −1.

The **reward** is the number the game gives you for one decision. A **return** is the reward from this move plus the discounted rewards from later moves. The discount is `gamma`. At `gamma = 0.99`, a reward one move later counts as 99% of a reward now.

The **advantage** is the return minus the value. If the value already predicted the return, the advantage is about 0 and the policy is not pushed. If the game went better than the value expected, the advantage is positive and that move is reinforced. The value head is the **baseline**. It exists to make the advantage less noisy.

**KL** (Kullback–Leibler divergence) measures how far two distributions are. The training loss adds a KL penalty between the current policy and the policy the run started from. That starting policy is the anchor. A large penalty keeps the net from throwing away what it already knew and playing one move forever.

## How one update works

```text
reset a game
repeat:
    policy scores the legal moves and picks one
    the environment applies the move (and the opponent's reply)
    record the move, its log-probability, the value, and the reward
until the game ends or max_plies is reached
turn those records into advantages
take a few PPO steps on that batch
```

PPO is proximal policy optimization. It is the update in `rl/ppo.py`. Three other choices were on the table:

- **REINFORCE with a baseline** is the same idea with one gradient step per batch and no clip. It is easier to read and noisier. Games against Stockfish are expensive, so throwing each game away after one step wastes them.
- **GRPO** (group relative policy optimization) uses the average reward of a group of samples as the baseline, instead of a learned value. That fits a language model drawing several answers to one prompt. Pawn already has a value head, and a chess game is one long trajectory, so the learned value is the baseline here.
- **PPO** reuses each batch for a few epochs. A clip stops one batch from moving the probabilities far from the policy that actually played the moves. A separate KL term pulls toward the run's starting weights, which is the supervised Pawn checkpoint once that model is plugged in.

The clip and the KL term do different jobs. The clip is about the policy that generated this batch. The KL term is about the policy you started the whole run from.

## Rewards

Two modes, chosen with `--reward`.

**`outcome`.** The reward is 0 on every move, then +1 for a win, 0 for a draw, or −1 for a loss. This is the result you actually care about, and it is the same quantity an Elo match measures. It arrives once per game. Most moves only learn through the return and the value baseline. With a weak net, games are long, draws are common, and the advantages are mostly noise. The repository's own match notes also say that limited-strength Stockfish gives away winning positions by repeating. An outcome reward then pays the net for surviving, including in positions it was losing.

**`eval_delta`.** A scorer turns the position into a number Phi between −1 and +1 (Stockfish's win probability, rescaled, or a toy material count). The reward for a decision is `gamma * Phi(next) − Phi(now)`. When the game ends, Phi is the result, not an engine score. With `gamma = 1` the rewards along a player's moves add up to `result − Phi(start)`. The policy is still aimed at the result. It just gets a hint on every move: this move made the evaluation go up or down. That hint is easier to learn from, and it is also biased. The net is tugged toward whatever the shallow search likes, including short-term material grabs the search overvalues. Each hint costs an engine search.

The two Stockfish processes are separate on purpose. The opponent plays at `--stockfish-elo` (Stockfish 16 allows 1320 to 3190) with a short movetime. The scorer is a second process with no strength limit, searching only `--eval-depth` plies. One process cannot do both. `UCI_LimitStrength` also caps analysis, so a reward from the weakened engine would copy that opponent's blind spots.

**Self-play** records both colors. A player's next state is the position after the opponent replies, not the position immediately after their own move. The player who gets mated often does not play the last move, so their result is attached to their previous decision. Because of that, `env.step(...).reward` is 0 in self-play. The numbers PPO uses are on the trajectories returned by `play_game`. Against random or Stockfish, `step` plays your move and the reply, and the reward on that step is the one used for training.

`--scorer material` is a toy stand-in that maps piece counts into Phi. It lets you try `eval_delta` before Stockfish is installed. It is not a third training objective.

## The files

Read them in this order.

`rl/config.py` holds `TrainConfig`, the knobs for a run: who you play, which reward, how many games, the learning rate, `gamma`, the PPO clip, and the KL coefficient. `resolved_scorer` picks Stockfish for `eval_delta` unless you override it.

`rl/encoding.py` turns a `python-chess` board into the tensors the net expects, using `pawn.board.encode_fen` and `pawn.board.uci_to_idx`. Square index 0 is a1. The move index is `from_square * 64 + to_square`, from the side to move (the board is mirrored when Black moves). Underpromotions share the queen's from-to slot, matching the original engine, so the head has 4096 scores and always promotes to a queen.

`rl/policy.py` defines the interface everything else calls: `forward_boards` returns masked logits, a value, and a legal-move mask. `ReferencePolicy` is the small net. `PawnTorchAdapter` wraps a real Pawn module. `load_ported_pawn` loads a checkpoint when the PyTorch port can be imported, and raises otherwise. `select_moves` samples a legal move. `action_logprobs` is the log-probability PPO's ratio uses. When the port is importable, that function calls the port's `legal_log_probs`.

`rl/reward.py` is the credit assignment. `step_reward` implements the two modes. `build_trajectories` splits a self-play game into one trajectory per color. `gae` turns rewards and values into advantages. On a truncated game the critic's value at the stopped position is the bootstrap. Black's bootstrap is the negative of White's, because the value is from the side to move and the game is zero-sum.

`rl/opponents.py` builds the other side of the board. `RandomOpponent` plays a random legal move. `MaterialScorer` is the toy Phi. `Stockfish` is one engine process, either limited for play or shallow for scoring. `find_stockfish` looks on `PATH` and in `/usr/games/stockfish`.

`rl/env.py` is the game. `reset` returns a board. `step(move)` applies a legal move and returns a `StepResult` with the next board, a reward, and whether the game is over (`terminated`) or was cut off (`truncated`). An illegal move raises `ValueError`. Against an opponent, one step includes their reply, so the next board is your turn again.

`rl/rollout.py` plays games and returns trajectories. `--workers 1` plays inside the training process, so the net can sit on a GPU. `--workers` greater than 1 plays in separate processes. Each process has its own Stockfish, which is the part that uses extra CPU cores. The small net runs on CPU inside those processes. The gradient update in the parent uses CUDA when `torch.cuda.is_available()` is true, otherwise CPU. The log line's `device` field is whichever one this machine actually used.

`rl/ppo.py` runs the PPO update: clip, value loss, entropy bonus, and the KL penalty to the starting policy. Advantages are normalized when the batch has some spread. If every advantage is the same, they are left alone, so a batch of identical rewards still produces a gradient.

`rl/eval.py` scores puzzles and estimates Elo. Puzzle scoring follows `pawn.engine.puzzle_accuracy`: the first move in the puzzle line is the opponent's, the net plays every odd ply, and the line must match unless the net's move is checkmate. Elo follows `play.mle_elo`: fixed `UCI_Elo`, alternating colors, and a game cut off by the ply limit counts as a draw in the score. This hook does not use `play.py`'s repetition filter, and it plays games one at a time.

`rl/train.py` is the loop and the command line. Each update appends one JSON object to the log. A puzzle row and an Elo row are appended at the end when you ask for them.

## Install

From the repository root, with PyTorch, NumPy, and python-chess available:

```bash
python -m pip install torch safetensors python-chess numpy pytest
```

Stockfish, when you want it:

```bash
sudo apt-get install -y stockfish
```

On macOS the usual install is `brew install stockfish`. If the `stockfish` command is not on your `PATH`, pass `--stockfish-path` with the binary, or rely on `find_stockfish`, which also checks `/usr/games/stockfish`.

## Exercises

Run these from the repository root. Each command is one block. Read the JSON line the command prints before you change a flag.

### 1. Reset a game and play one legal move

```bash
python -c "import chess; from rl.env import ChessEnv; from rl.opponents import RandomOpponent; env = ChessEnv(mode='random', opponent=RandomOpponent(0)); board = env.reset(); move = next(iter(board.legal_moves)); result = env.step(move); print(move.uci(), result.reward, result.terminated, result.board.fen())"
```

The reward is 0. The game is not over. That is the outcome reward: nothing happens until someone wins, loses, or draws.

### 2. Watch a dense reward

This uses the toy material scorer, not Stockfish. The position is White to move, capturing a queen.

```bash
python -c "import chess; from rl.env import ChessEnv; from rl.opponents import MaterialScorer, RandomOpponent; env = ChessEnv(mode='random', reward_mode='eval_delta', opponent=RandomOpponent(0), scorer=MaterialScorer(), gamma=1.0); env.reset(fen='k7/8/8/8/8/8/8/q3Q2K w - - 0 1'); print(env.step(chess.Move.from_uci('e1a1')).reward)"
```

The number is positive. White's material evaluation went up, and Black's reply cannot immediately win the queen back.

### 3. One training update against a random opponent

```bash
python -m rl.train --opponent random --reward outcome --updates 1 --games 2 --workers 1 --max-plies 8 --ppo-epochs 1 --device cpu
```

`truncated` will be 2 if neither game finished. `mean_reward` will be 0. That is the sparse-reward problem, not a broken loop. `entropy` near 3 means the policy is still close to uniform over the roughly 20 legal moves in a typical position (`log(20)` is about 3.0). `device` is `cpu` unless CUDA is visible.

### 4. The same update with a dense reward

```bash
python -m rl.train --opponent random --reward eval_delta --scorer material --updates 1 --games 2 --workers 1 --max-plies 8 --ppo-epochs 1 --device cpu
```

`mean_abs_reward` should now be above 0 even when games are cut off. `mean_reward` can be positive or negative. A random policy often makes the material evaluation worse.

### 5. Turn the KL penalty up and down

```bash
python -m rl.train --opponent random --reward eval_delta --scorer material --updates 1 --games 4 --workers 1 --max-plies 8 --kl-coef 0 --ent-coef 0 --device cpu
```

```bash
python -m rl.train --opponent random --reward eval_delta --scorer material --updates 1 --games 4 --workers 1 --max-plies 8 --kl-coef 1 --ent-coef 0 --device cpu
```

With `--kl-coef 0` the policy can move away from its starting weights. `kl_to_start` grows and `entropy` can drop. With `--kl-coef 1` the penalty dominates and `kl_to_start` stays near 0. The anchor is whatever the run started from. If you later pass `--load`, the anchor becomes the loaded weights, and a saved `reference` tensor in that checkpoint is reused so a resumed run does not treat the halfway net as a new anchor.

### 6. Self-play

```bash
python -m rl.train --opponent selfplay --reward outcome --updates 1 --games 2 --workers 1 --max-plies 4 --device cpu
```

You get two trajectories per game, one per color. `white_wins`, `black_wins`, `draws`, and `truncated` are from White's point of view. There is no `agent_wins` field, because both sides are the learning policy.

### 7. Stockfish

Outcome reward, four very short games. Most of them will be cut off, so the outcome is still 0.

```bash
python -m rl.train --opponent stockfish --reward outcome --updates 1 --games 4 --workers 2 --max-plies 8 --stockfish-elo 1320 --movetime 0.05 --device cpu
```

Dense Stockfish reward. This is the setting used in the recorded run further down, with a slightly longer game.

```bash
python -m rl.train --opponent stockfish --reward eval_delta --updates 1 --games 2 --workers 2 --max-plies 12 --stockfish-elo 1320 --movetime 0.05 --eval-depth 3 --device cpu
```

`--workers 2` runs two games at once, each with its own Stockfish processes. The `seconds` field is wall clock for that update, not the sum of the games.

### 8. Puzzle hook

`tests/rl/fixtures/mini_puzzles.csv` has two constructed mate-in-one lines. It is not the DeepMind 10,000-puzzle set.

```bash
python -m rl.train --opponent random --reward outcome --updates 1 --games 1 --max-plies 2 --puzzles tests/rl/fixtures/mini_puzzles.csv --device cpu
```

The last JSON line has `"kind": "puzzle"`. The reference net solves these only by luck. The protocol matches the original engine: the first move is played for the opponent, then the net must play the rest, and any checkmate counts.

The full public set, when you have it:

```bash
python -m rl.train --opponent random --reward outcome --updates 1 --games 1 --max-plies 2 --puzzles data/puzzles.csv --puzzle-limit 50 --device cpu
```

### 9. Elo hook

Two games, cut off at 16 plies, against Stockfish at Elo 1320. Truncated games count as draws, which is the same convention as `play.py`.

```bash
python -m rl.train --opponent random --reward outcome --updates 1 --games 1 --max-plies 2 --eval-games 2 --eval-levels 1320 --eval-max-plies 16 --movetime 0.05 --device cpu
```

Read `truncated` inside the level object. If every game was truncated, `score` is 0.5 and `estimated_elo` equals the opponent's Elo. That number is the formula doing what it was asked, not a measurement of playing strength. A real comparison uses hundreds of games and a high ply cap, the way `results/matches.md` does, and even those numbers have the draw caveat in that file.

### 10. Read a log line

```bash
python -c "import json; row = json.loads(open('rl/runs/cpu_smoke.jsonl').readline()); print(row['kind'], row['device'], row['mean_reward'], row['entropy'], row['kl_to_start'], row['value_loss'])"
```

| Field | Meaning |
|---|---|
| `mean_reward` | Average per-move reward. Outcome mode stays at 0 until games finish. |
| `mean_abs_reward` | Average size of the reward, so gains and losses do not cancel in the summary. |
| `entropy` | How spread out the move distribution is. Near 3 is still exploring. Near 0 means one move has almost all the probability. |
| `kl_to_start` | Distance from the starting policy. Near 0 means the anchor is holding. |
| `approx_kl` | Distance from the policy that played this batch. The early stop watches this. |
| `clip_frac` | Fraction of moves whose probability ratio hit the PPO clip. |
| `value_loss` | How far the value head is from the observed returns. |
| `explained_variance` | 1 means the value head predicted the returns. 0 means it did no better than predicting the average. Negative means it did worse. |
| `truncated` | Games cut off at `--max-plies` rather than won, lost, or drawn. |

## A run that was actually executed

Command, from the repository root, on CPU, with the reference policy (4,353 parameters). Stockfish 16 was at `/usr/games/stockfish`. `torch.cuda.is_available()` was false, and the log says `"device": "cpu"`. The whole command took about 6 seconds.

```bash
python -m rl.train --opponent stockfish --reward eval_delta --updates 2 --games 4 --workers 2 --max-plies 16 --stockfish-elo 1320 --movetime 0.05 --eval-depth 3 --ppo-epochs 2 --seed 0 --device cpu --puzzles tests/rl/fixtures/mini_puzzles.csv --eval-games 2 --eval-levels 1320 --eval-max-plies 16 --log rl/runs/cpu_smoke.jsonl
```

The log file is `rl/runs/cpu_smoke.jsonl`. Running the same command again landed in the same range (negative rewards, entropy near 3, KL near 0, all games truncated) but not on the same digits. Stockfish's movetime search is not a pure function of the position, and each worker process has its own random stream. Treat the file as one finished run.

The four lines, abbreviated to the fields that matter:

Update 0: 4 games, all truncated at 16 plies, 32 transitions, `mean_reward` −0.110, `mean_abs_reward` 0.123, `value_loss` 0.251, `entropy` 3.057, `kl_to_start` about 0, `approx_kl` 0, `clip_frac` 0, `explained_variance` −1.73, `policy_loss` about 0, 2 PPO epochs, 2.194 seconds.

Update 1: again 4 truncated games, `mean_reward` −0.092, `mean_abs_reward` 0.108, `value_loss` 0.204, `entropy` 3.157, `kl_to_start` about 0, `explained_variance` −1.53, 0.958 seconds.

Puzzle hook on the two fixture mates: accuracy 0.0 over 2 puzzles.

Elo hook: 2 games at 1320, both truncated, recorded as 2 draws, score 0.5, `estimated_elo` 1320.

What that does and does not say:

- The loop ran. Rewards were finite and not all zero. The value loss moved. The KL to the starting policy stayed at numerical noise (around 1e-8), so this short run did not meaningfully change the move distribution. Entropy staying near 3 says the same thing.
- The negative average reward means the reference policy's moves made the shallow Stockfish evaluation worse, which is what you would expect from a randomly initialized 4k-parameter net.
- Negative explained variance means the value head, which starts at 0, was a worse predictor of these returns than the average return. Two updates are not enough for it to catch up.
- The puzzle score is 0 of 2. That is the reference net, not Pawn, and not the 10,000-puzzle benchmark.
- The Elo of 1320 is the even-score formula on two truncated games. It is not a rating.

No GPU numbers were measured. This machine has no CUDA device.

## Tests

```bash
python -m pytest tests/rl -q
```

On this checkout that is 29 tests. They cover the reward math, legal-move masking, a PPO step that increases the probability of a rewarded move, self-play trajectories, two worker processes, one Stockfish eval-delta step, and the puzzle rule (exact move, any mate, and a miss).

## The Pawn adapter

`load_ported_pawn` looks for this import, which is the API on branch `cursor/pytorch-backend-f0fd` (not merged into this branch):

```text
from pawn import load, encode_boards, legal_mask, select_moves, legal_log_probs
model = load("weights/pawn-1m")
logits, value_logit = model(pieces, aux)
```

`logits` is `(batch, 4096)`, `value_logit` is `(batch,)`. `legal_mask(boards)` returns a boolean mask of that same shape. `legal_log_probs(logits, mask)` is the differentiable log-softmax over legal moves. The move index is `from_square * 64 + to_square` from the side to move.

On this branch the `pawn` package is still the MLX code and does not export those names, so this raises:

```bash
python -m rl.train --policy pawn --checkpoint weights/pawn-1m --updates 1 --games 1 --max-plies 2
```

The error text starts with `ADAPTER STUB`. Training with `--policy reference` does not need the port.

When that branch is on the import path ahead of this checkout, the same command loads the checkpoint and trains. A check that was run that way, without merging the branch:

- `load_ported_pawn` on `weights/pawn-1m` built a module with 942,057 parameters.
- A greedy move from the start position was `e2e4`. The mapped value was about +0.051. The start position had 20 legal moves in the mask.
- A backward pass through `legal_log_probs` produced a non-zero gradient.
- The same two fixture mates used above scored 2 of 2 under the real net. That is a wiring check on two hand-built positions, not the published 74.6% puzzle result.
- `python -m pytest tests/rl -q` passed 29 tests against that import path, including a 2-worker, 2-ply PPO update on the loaded net. The same 29 tests pass on this branch without the port.

After the port is merged, the comparison to the supervised baseline is: puzzle accuracy and Elo of `weights/pawn-1m`, versus the same checkpoint after RL, using the hooks in `rl/eval.py`. The supervised `train.py` stays the baseline and is not modified by this work.
