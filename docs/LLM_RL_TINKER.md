# Learning chess with a language model on Tinker

This folder is a small reinforcement-learning exercise next to Pawn. Pawn is a tiny board network. This experiment asks a large language model to read a chess position as text and answer with one move. The training service is [Tinker](https://tinker-docs.thinkingmachines.ai/), from Thinking Machines.

The default model is **Inkling 2 Small**, id `thinkingmachines/Inkling-2-Small`. It has about 594 billion parameters in total. For each token it uses about 17 billion of them. That is a mixture-of-experts model: most of the parameters stay idle on any one token. The prices below are for the 64K training version of that model.

Inkling 2 Mini's free id, `thinkingmachines/Inkling-2-Mini:peft:65536:free`, is an optional smoke test. It is not the default. Free means the price snapshot says $0. It does not mean the run is unlimited. Mini is still capped, and a free account on Tinker must have a positive prepaid balance.

Nothing in this code contains an API key. A live call reads `TINKER_API_KEY` from the environment. This repository was checked with that variable unset. No request was sent to Tinker.

## How this differs from Pawn

Pawn, described in the repository README, is a chess program of about 0.94 million parameters. It looks at the 64 squares directly. One forward pass produces a move. It cannot play an illegal move, because illegal moves are masked out before it chooses. It was trained by copying Stockfish: the training file says "this move is good" and the network learns to imitate that. That style is supervised learning. On the public puzzle file it solves 74.6% of the puzzles. On held-out positions it matches Stockfish's best move 53.9% of the time. Those two numbers are the comparison targets. This package has not reproduced them.

Inkling 2 Small is a different kind of model.

- It reads **text**. We write a paragraph that contains the FEN (the board written as a line of letters) and the legal moves. It writes text back. We then try to find a move in that text.
- It is a **mixture-of-experts transformer** with hundreds of billions of parameters, not a 1 million parameter board network. We do not train the whole model. Tinker trains a small LoRA adapter: a few extra matrices laid on top of the frozen model. Rank 32 is the cookbook's usual starting rank.
- Pawn's move head is a classifier over squares. Inkling was trained to continue a conversation. We have to tell it, in words, that the answer should be a UCI move such as `e2e4`.
- Because the answer is text, the model can say something that is not a legal move. Pawn cannot. We give those replies a penalty.
- Pawn's training signal is a soft distribution over Stockfish's top lines. Here the model samples several answers, we score them, and we nudge it toward the answers that scored better than the others from the same position. That is reinforcement learning.

Both projects use the same outside sources of chess truth: Lichess's public evaluation dump (Stockfish's top lines) and DeepMind's puzzle file from the searchless-chess paper.

## A little Python, then the chess words

A `.py` file is a module. The line `import chess` loads the python-chess library so the file can use it. `def score_reply(...)` defines a function. The code under that line runs only when something calls the function. `if parsed.status != "legal"` is a branch: one path for a real move, another path for everything else.

You run a module from the pawn repository folder (the folder that contains `llm_rl` and `docs`):

```
python3 -m llm_rl estimate
```

`python3 -m llm_rl` means "run the `llm_rl` package as a program." If your machine has `python` instead of `python3`, use that name the same way:

```
python -m llm_rl estimate
```

A FEN is one line that describes a position: where the pieces are, whose turn it is, and whether castling is still allowed. A UCI move is the from-square and the to-square, such as `e2e4`. A promotion adds a piece letter: `e7e8q`.

A **reward** is a number we give one reply. Higher is better. An **advantage** is that reward compared with the other replies for the same position. A positive advantage means "this reply was better than average for this position."

## What is in `llm_rl/`

| File | Job |
| --- | --- |
| `prompts.py` | Builds the paragraph the model reads, and finds a move in the reply |
| `rewards.py` | Turns a reply into a number |
| `data.py` | Reads a Lichess-shaped JSONL file and `puzzles.csv`, and holds out an eval split |
| `advantages.py` | Centers rewards inside a group |
| `datums.py` | Lays tokens out the way Tinker's loss functions expect |
| `loop.py` | The GRPO training step |
| `sft.py` | Optional supervised warm-start on the best move |
| `cost.py`, `pricing.py`, `pricing_snapshot.json` | Token and dollar estimates from a saved price list |
| `config.py` | Defaults, including the hard caps |
| `mock_client.py` | A local stand-in that never calls the network |
| `tinker_client.py` | The real Tinker calls, used only with `--spend` |
| `cli.py` | The commands below |
| `fixtures/` | A tiny synthetic eval file and four real puzzle rows, so you can run the mock without downloading anything |

## The prompt

For the starting position the user message looks like this, shortened:

```
Your entire reply is one line: a single legal UCI move, then stop.
Example line: e2e4
A promotion looks like e7e8q.
Do not explain. Do not write a plan, a thought, or any word before the move.

FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
Side to move: white
Legal moves: a2a3 a2a4 b1a3 b1c3 ...
```

The legal-move list is there so the model does not have to invent the rules from memory. We still check the answer. Listing a move in the prompt is not the same as playing it.

Inkling also expects a thinking-effort setting. The renderer inserts that message. We do not write it ourselves. The [Inkling skill](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/skills/inkling/SKILL.md) and the [thinking-effort guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) say to set effort on purpose. This experiment uses `0.0`, the "none" preset. Effort `0.0` asks for little reasoning. It is not a hard switch: the model may still open a thought. The cookbook's own sampler budgets 4096 tokens below effort 0.2, because a thought that is cut off mid-structure does not contain the answer. We do not copy that 4096 budget. A chess move is one line, and a 4096-token thought would blow the dollar cap on Inkling 2 Small. Sampling stops on the renderer's end-of-turn token ids (`get_stop_sequences()`, which is how `tml_v0` signals `ModelEndSampling`) and, when the types match, on a newline, so a one-line reply can end. `max_completion_tokens` is 128, which is headroom for that line plus the stop, not a budget for a chain of thought. Higher effort, such as the renderer default `0.9`, can spend thousands of tokens before the move. Leave effort at `0.0` for this task.

The live renderer is `tml_v0`, chosen by `model_info.get_recommended_renderer_name`. Do not call `tokenizer.encode` on the prompt. The Inkling tokenizer has no chat template, so a raw encode is the wrong token sequence. The mock client does not have that renderer. It turns each character into a byte and labels its token counter `mock-utf8-bytes`. Those counts are not Inkling tokens.

## Parsing, and the penalty

`parse_model_move` looks for the first token shaped like a UCI move. `E2E4`, a move inside a code fence, and "I choose e2e4" all count as `e2e4`. If the text has no UCI shape, we try a short algebraic move such as `Nf3`. If the first UCI token is not legal, we do not go hunting for a second move. Old castling spelling (`e1h1`) is accepted when the normal spelling (`e1g1`) is legal.

A reply only counts when the renderer saw a clean end (`ParseTermination` other than `MALFORMED`). `parse_response` falls back to the raw decode when a thought is cut off. That raw decode can contain a move-shaped fragment. Scoring that fragment as a success trains the model to keep thinking. The free-tier smoke showed the pattern: step 0 trained 8 rows (loss 11.0, 2,122 train tokens) with legal rate 0.5 and best-move rate 0.375. Prompts on that run were about 204-263 tokens. Steps 1-3 each sampled 512 tokens, which is 8 replies at the old 64-token cap, with legal rate 0 and no update. Overall, 4 of 32 replies were legal. The renderer's end-of-turn stop ids were already passed to `SamplingParams`. Those stops did not fire inside 64 tokens. That is what a thought looks like when `max_tokens` cuts it before `ModelEndSampling`. `effort=0.0` does not forbid that thought. The [thinking-effort guide](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) says so, and the cookbook sampler uses 4096 tokens below effort 0.2 for that reason.

`train` now runs one supervised step first. The target is the bare move, at the same effort as sampling, so the sampler starts from "write `e2e4` and stop." An exact one-line reply also gets a format bonus of 0.5 on top of the move-quality reward. A cut-off reply scores -1 even if the unfinished text contains a UCI token. Pass `--sft-steps 0` to skip the warm-start.

Anything we cannot read, and any illegal move, gets `illegal_reward`, default `-1`. A legal move is never given that penalty. The two cases are counted separately, so a run can show "half the replies were illegal" rather than hiding that inside the average reward.

## Rewards

Lichess stores `cp` and `mate` from White's point of view. Pawn's `prep.py` flips that when Black is to move. `rewards.py` does the same, with the same centipawn curve (`1 / (1 + exp(-0.00368208 * cp))`).

For a legal move that appears in the top lines:

- the best line scores `1`
- a line whose side-to-move win probability is `0.02` worse scores about `1/e`, roughly `0.37`
- a legal move that is not in the lines scores `0`

`0.02` is the same temperature Pawn uses when it builds a soft target over Stockfish's lines. The best move is the one with the highest win probability for the side to move, not the highest White score. On Black's turn a more negative White `cp` is the better move.

If a position has no saved lines and you pass `--stockfish`, a local Stockfish binary scores the move instead. The engine searches the position (that number is the value of the best move), then searches again after the played move and flips the score, because the second search speaks for the opponent. The same gap formula turns those two numbers into a reward. This path was checked once, offline, with Stockfish 16 at depth 4. The position was `4k3/8/8/8/8/8/q7/R3K3 w Q - 0 1` (a free black queen on a2). The side-to-move win probability before the move was `0.8776`. Capturing the queen with `a1a2` scored `1.0`. The quiet king move `e1d1` scored `0.0`. The unit test only checks the inequalities (capture near 1, quiet near 0), so a different Stockfish build can pass without matching those decimals.

Puzzle reward is off by default. Turn it on with `--puzzle-reward` and a legal move that matches the solution, or that checkmates, adds `1`. Lichess counts any mate. The puzzle file's first move is the opponent's move. The model sees the position after that move, and the target is the second move. Training puzzles and eval puzzles are different rows. Puzzle positions are also removed from the Lichess stream, which is what `prep.py` does, so a puzzle square is not also a normal training position.

The held-out split is a hash of the position (or the puzzle id), not "the first N lines." With the sample files and seed 0, the loader kept 9 Lichess rows, excluded 1 because it was a puzzle position, put 8 in train and 1 in the held-out set, and kept all 4 puzzles for scoring because puzzle reward was off.

## Why GRPO

GRPO (Group Relative Policy Optimization, Shao et al., DeepSeekMath, 2024) samples several answers to the **same** prompt and uses the average of that group as the baseline. A chess reply is one short action with one number attached. The answers for one FEN are comparable, so we do not need a second network to guess the value of the position.

Tinker's own first RL tutorial does exactly this, and so does `compute_advantages` in `tinker_cookbook/rl/data_processing.py`:

```
advantage = reward - mean(rewards in the group)
```

The paper also divides by the group's standard deviation. This code does not, unless you set `normalize_advantage_std`. A tiny standard deviation makes the advantage huge when the group almost agrees. Tinker's tutorial and that cookbook function only subtract the mean. If every reward in the group is the same, every advantage is zero and the group is skipped. There is nothing to learn from a tie.

The loss sent to `forward_backward` defaults to `importance_sampling`. That is the loss in tutorial 104. It reweights each token by how much the training policy has moved away from the policy that sampled the token. We take one update on the samples we just drew, so that ratio is about 1 and the update behaves like REINFORCE with a group baseline. PPO and CISPO clip the ratio. The clip matters when you reuse a batch for several updates. Those names are accepted (`--loss ppo`, `--loss cispo`, `--loss dro`) if you change the loop later. They are not the default.

Prompt tokens get advantage 0. We do not want the update to rewrite the question. Completion tokens all get the group's advantage. That layout is the one on the [Loss Functions](https://tinker-docs.thinkingmachines.ai/tinker/losses/) page and the [SDK cheatsheet](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/).

## The loop

Each step:

1. Take a batch of positions (default 2).
2. Render each prompt locally. This does not call the training API.
3. If the worst case for this step would pass the token cap, stop before any request.
4. Snapshot the current weights and sample `group_size` replies (default 4) at temperature `1.0`. The Inkling scripts sample at temperature 1. Eval uses temperature 0 when you write that sampler yourself.
5. Score every reply.
6. Center the rewards. Drop groups that are tied.
7. Call `forward_backward` with the loss, then `optim_step` once.

Sampling uses the weights from the start of the step (`save_weights_and_get_sampling_client`). That is the on-policy sampler in the cheatsheet.

The learning rate is a starting point, not a tuned value. The cookbook's `get_lr` is `reference_lr * multiplier` from `lr_multipliers.json` (`reference_lr` 0.00075). Inkling 2 Small's multiplier in that file is `0.57`, so the supervised starting point is `0.0004275`. The Inkling skill says to start RL near `0.1` times `get_lr`, which is `0.00004275` (`4.275e-05` in the estimate JSON). Mini's multiplier is `0.72`, so its RL start is `0.000054`. `tinker-cookbook` was not installed here, so `get_lr()` itself was not called. The numbers are the snapshot of that file, retrieved with the prices on 2026-12-06. If the cookbook is installed later, the code calls `get_lr` and says so in the JSON.

## Caps, and what a step costs

These prices are per million tokens, from [models.json](https://tinker-docs.thinkingmachines.ai/tinker/models.json) on 2026-12-06, also shown on the [models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) page.

| Id | Role | Prefill | Cached prefill | Sample | Train |
| --- | --- | --- | --- | --- | --- |
| `thinkingmachines/Inkling-2-Small` | default | $0.30 | $0.03 | $1.00 | $1.50 |
| `thinkingmachines/Inkling-2-Small:peft:262144` | 256K train, not the default | $0.30 | $0.03 | $1.00 | $3.00 |
| `thinkingmachines/Inkling-2-Mini` | paid Mini, used only as a comparison price | $0.15 | $0.015 | $0.50 | $0.75 |
| `thinkingmachines/Inkling-2-Mini:peft:65536:free` | optional smoke test | $0 | $0 | $0 | $0 |

Prefill is the prompt, charged when sampling. Sample is the generated text. Train is the forward-backward pass. A forward pass made by the training client is billed at the train price. Cached prefill is the discount if the service reuses a prompt. The headline estimate does **not** assume a cache hit. A second figure assumes that, inside a group, one sample pays full prefill and the rest pay the cached price. Both are estimates.

The headline Small estimate uses the lengths we expect after the format fix, not a guess that every sample rambles to the cap:

- 1 supervised warm-start step on 2 positions, then 2 RL steps, 2 positions per step, 4 samples each (16 RL samples)
- prompt length 263 tokens, the high end of the 204-263 prompts measured on the free-tier smoke
- 8 completion tokens for a finished one-line move plus the end token

```
prefill = 16 * 263 = 4208
sample  = 16 * 8   = 128
rl train = 16 * (263 + 8) = 4336
sft train = 2 * (263 + 8) = 542
train = 4336 + 542 = 4878
dollars = 4208 * 0.30/1e6 + 128 * 1.00/1e6 + 4878 * 1.50/1e6
        = 0.0087074
```

`python3 -m llm_rl estimate` printed `billed_usd_estimate` `0.0087074` and `billed_tokens` `9214`. The same command's `worst_case_usd_estimate` is `0.0135074` (`13054` tokens) if every RL sample instead hits the 128-token cap. The spend gate uses that worst case. Both are estimates. The ceiling is `$0.25`. The hard caps on the default are 2 RL steps and 25,000 tokens. `13054` is under `25000`. A longer run must raise both the limit and the hard cap (`--steps` and `--hard-max-steps`, or `--max-tokens` and `--hard-max-tokens`). If the worst-case estimate then exceeds `$0.25`, a live run stops unless you pass `--accept-estimated-cost`.

The free smoke test (`--smoke-free`) allows 4 RL steps, 1 warm-start step, and 100,000 tokens. Its billed estimate is `$0`. The same realistic token plan priced as paid Mini 64K was `paid_equivalent_usd_estimate` `0.0083009` (`17886` tokens). The worst-case token count for that preset is `25566`, still under the cap, and its billed worst case is `$0` because the free id's snapshot prices are zero. That paid-equivalent number is not a bill. Free training is rate limited, and the pricing page says a prepaid account needs a positive balance even for the free tier.

Token accounting in the loop counts, with no cache discount:

- prefill: prompt length times the number of samples
- sample: the completion lengths that actually came back
- train: prompt length plus completion length, only for rows that were sent to `forward_backward`

The check **before** the step uses the completion cap, so a step that might exceed the budget is not started. Degenerate groups still cost prefill and sample tokens. They do not cost train tokens, because they are not sent.

An unknown model id is an error. The estimator will not assume an unknown model is free.

## Supervised warm-start

The `sft` command copies the best saved move (or the puzzle solution, if puzzle reward is on) for a few steps of cross-entropy. Prompt tokens have weight 0. The move tokens have weight 1. The live path renders that pair with `build_supervised_example` at the same effort as sampling, then shifts the sequence the way `datum_from_model_input_weights` does in the cookbook. The mock path does not have the Inkling renderer, so it concatenates byte tokens instead.

`compare` runs SFT and then RL on the **same** trainer. On a live run that is one LoRA client. On the mock, the sampler does not read the updated weights, so the reward does not rise between the two phases. The mock compare only checks that both phases run.

## Eval

Three numbers, on purpose the same three ideas as Pawn:

| Metric | What it counts | Pawn's reported figure |
| --- | --- | --- |
| Legal-move rate | Share of replies that parse to a legal move | Pawn is 100% by construction, because illegal moves are masked |
| Best-move match | Share of positions where the reply is the top line for the side to move. An illegal reply is a miss | 53.9% on Pawn's held-out positions |
| Puzzle accuracy | The full solution line. The first move is the opponent's. Any checkmate counts | 74.6% on the 10,000-puzzle file |

Pawn's puzzle number is comparable only if you score that same file and you did not train on any of those puzzles. With `--puzzle-reward`, scoring uses the held-out puzzle split only, and it is not the 74.6% comparison.

`eval` reads a JSONL file of `{ "fen": "...", "text": "..." }` and does not call Tinker. The FEN has to be the position the policy was shown, including the clocks python-chess writes, because the lookup is on the full FEN string.

## Commands

Install python-chess if it is not already installed. The pawn project already lists it. This does not spend Tinker credit.

```
python3 -m pip install "python-chess>=1.999"
```

From the pawn repository folder, print the Small estimate:

```
python3 -m llm_rl estimate
```

Print the free Mini smoke estimate:

```
python3 -m llm_rl estimate --smoke-free
```

Run the loop on the local mock, using the sample files. This does not call Tinker.

```
python3 -m llm_rl train --mock --data llm_rl/fixtures/lichess_sample.jsonl --puzzles llm_rl/fixtures/puzzles_sample.csv
```

The same for the supervised warm-start:

```
python3 -m llm_rl sft --mock --data llm_rl/fixtures/lichess_sample.jsonl --puzzles llm_rl/fixtures/puzzles_sample.csv
```

SFT then RL, still on the mock:

```
python3 -m llm_rl compare --mock --data llm_rl/fixtures/lichess_sample.jsonl --puzzles llm_rl/fixtures/puzzles_sample.csv
```

Ask for a live run with no key. This exits with status 2 and sends nothing:

```
python3 -m llm_rl train
```

Print the estimate and send nothing, even if a key is set, unless you also pass `--spend`:

```
python3 -m llm_rl train --dry-run
```

Run the tests:

```
python3 -m unittest discover -s llm_rl/tests -t .
```

Set a key only when you mean to. Do not commit it and do not paste it into a file in this repository.

PowerShell:

```
$env:TINKER_API_KEY = "paste-your-key-here"
```

bash:

```
export TINKER_API_KEY=paste-your-key-here
```

A live run also needs the SDK. Installing it does not by itself spend credit. A later `--spend` run does, up to the caps.

```
python3 -m pip install tinker tinker-cookbook
```

Then, and only then, a capped live run is:

```
python3 -m llm_rl train --spend --data path/to/lichess.jsonl --puzzles path/to/puzzles.csv
```

`--spend` is the confirmation. The step cap, the token cap, and the `$0.25` ceiling still apply. The Lichess dump is large. `--max-positions 1000` stops the loader early. Puzzle rows to download, when you want the real 10,000, are at `https://storage.googleapis.com/searchless_chess/data/puzzles.csv`. The sample file in `llm_rl/fixtures/` is four rows from that public format, not the full file.

Optional local engine, still no Tinker call:

```
python3 -m llm_rl train --mock --stockfish --stockfish-path /usr/games/stockfish --stockfish-depth 4 --data llm_rl/fixtures/lichess_sample.jsonl --puzzles llm_rl/fixtures/puzzles_sample.csv
```

On the sample file every training position already has lines, so Stockfish is not asked. It runs when a position has no lines. The unit test is the run that actually opened the engine.

## What was run, and what was not

Verified on this machine, with `TINKER_API_KEY` unset:

- `python3 -m unittest discover -s llm_rl/tests -t .` — 38 tests, all passing. That includes parsing, the reward math, a truncated reply that contains `e2e4` scoring as unparseable, the held-out split, the datum shift, a mock GRPO loop, a fake Tinker SDK object driving the same loop (stop list `["<stop>", "\n"]`), the cost formula, and the command-line gates.
- `python3 -m llm_rl estimate` — Small headline `billed_usd_estimate` `0.0087074` (9,214 tokens) and worst case `0.0135074` (13,054 tokens). Both are estimates. Both sit inside the cap.
- `python3 -m llm_rl estimate --smoke-free` — billed `$0`. Paid-equivalent estimate `0.0083009` at Mini's paid 64K rates for the realistic token plan.
- `python3 -m llm_rl train --mock` on the fixture files — `api_called` false. One SFT step (812 byte-tokens), then two RL steps. Legal-move rate `0.5` on both RL steps (the mock's script writes two legal replies and two bad ones per group of four). `n_truncated` was 0. Best-move match `0.125` then `0.0`. Mean reward about `-0.06` then `-0.12`, which is higher than before the format bonus. These byte counts are not Inkling tokens. The mock loss number is the number of training rows, not a model loss.
- `python3 -m llm_rl sft --mock` on the same files — two steps, `1670` byte-tokens of train tokens, no sampling. Cross-entropy. Not a chess result.
- `python3 -m llm_rl compare --mock` — both phases on one mock trainer. The note in the JSON says the sampler does not change.
- `python3 -m llm_rl train` with no key — exit 2, `api_called` false.
- `python3 -m llm_rl eval` on the four sample puzzles with a script that plays the recorded answer — accuracy `1.0`. That script is not a model, and four puzzles are not the 10,000-puzzle file.
- Stockfish 16, depth 4, one constructed position, as described above. The binary on this machine was `/usr/games/stockfish`.

Not verified against the live API:

- `ServiceClient`, `create_lora_training_client`, `sample`, `save_weights_and_get_sampling_client`, `forward_backward`, and `optim_step` were not called on Tinker. The adapter was run against an in-memory fake with the same method names.
- `tinker` and `tinker-cookbook` were not installed, so the Inkling renderer, `get_lr()`, and `get_tokenizer()` were not executed.
- No legal-move rate, best-move match, or puzzle accuracy has been measured for Inkling 2 Small or Inkling 2 Mini. The mock's `0.5` legal rate is the scripted stand-in, not the model.
- The full puzzle CSV and the Lichess evaluation dump were not downloaded.

## Sources

The API shape follows these pages, read for this code rather than remembered:

- [Tutorial 104, first RL](https://tinker-docs.thinkingmachines.ai/tutorials/basics/first-rl/) — group-relative advantages, skip tied groups, `importance_sampling`, one `optim_step` per batch
- [Loss functions](https://tinker-docs.thinkingmachines.ai/tinker/losses/) — datum shift, which fields each loss accepts
- [SDK cheatsheet](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/) — `ServiceClient` reads `TINKER_API_KEY`, LoRA client, `SamplingParams`, `AdamParams`
- [Reinforcement learning cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/rl/) and [`compute_advantages`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/data_processing.py) — center rewards inside the group
- [tml-renderers](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/tml-renderers/) and the [Inkling skill](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/skills/inkling/SKILL.md) — effort, do not raw-encode prompts, `get_recommended_renderer_name`
- [`lr_multipliers.json`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/lr_multipliers.json) and [`hyperparam_utils.py`](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/hyperparam_utils.py) — the learning-rate snapshot
- [Models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) and [models.json](https://tinker-docs.thinkingmachines.ai/tinker/models.json) — the price snapshot dated 2026-12-06
