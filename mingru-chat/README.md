# mingru-chat — a tiny multi-turn chatbot built on minGRU

A small chat model that uses **minGRU** instead of attention, made to train and run on weak hardware such as a
laptop CPU.

minGRU comes from [*Were RNNs All We Needed?*](https://arxiv.org/abs/2410.01201) (Feng et al., 2024). Its
gate depends only on the current token, never on the previous hidden state, which gives it two modes:

| | How it runs | Why it matters |
|---|---|---|
| **Training** | Whole sequence at once with a parallel scan (log-space, Heinsen 2023) | Trains like a Transformer, not slowly token by token like a classic GRU or LSTM |
| **Chatting** | One token at a time with a fixed-size state | Every token costs the same at turn 1 and turn 1000; memory never grows |

`selftest.py` checks that the two modes give the same output.

## Model

Each of the `n_layers` blocks is

```
x = x + W_out · minGRU(causal_conv4(RMSNorm(x)))     mixes information across tokens (recurrent)
x = x + SwiGLU(RMSNorm(x))                           per-token processing
```

The short causal depthwise convolution looks at the last 4 tokens. It is cheap and also keeps only a
fixed-size buffer while chatting. Embeddings and the output layer are tied. The tokenizer is a byte-level
BPE with 8192 tokens, trained on the chat data.

| Preset | dim × layers | Parameters | fp32 size | int8 size |
|---|---|---|---|---|
| `tiny` | 256 × 4 | 4.9M | 20 MB | ~6 MB |
| `small` | 384 × 6 | 12.5M | 50 MB | ~14 MB |
| `base` | 512 × 8 | 26M | 105 MB | ~28 MB |
| `large` | 768 × 12 | 81M | 323 MB | ~83 MB |

## Chat format and data

```
<|bos|><|user|>Hi<|end|><|assistant|>Hello! How can I help you today?<|end|><|user|>...<|end|><|assistant|>...<|end|>
```

`prepare_data.py` downloads two Apache-2.0 datasets from Hugging Face:

- **everyday-conversations** (HuggingFaceTB): 2.2k short, simple multi-turn chats, repeated 3× because a small
  model learns them most easily.
- **smol-smoltalk** (HuggingFaceTB): the chat mix made for SmolLM2's small models. It keeps the general-chat
  subsets (`smol-magpie-ultra-short`, `openhermes-50k`, `smol-contraints`, `explore-instruct-rewrite`) and
  leaves out code and long documents.

One smol-smoltalk shard (the default) gives about 95k conversations and 87M tokens. That's more than a CPU run
gets through.

## Quick start

```bash
pip install -r requirements.txt
python -I selftest.py                                   # mechanics checks, a few seconds
python -I prepare_data.py --out data/                   # download + tokenizer + token files, ~5 min
python -I train.py --data data/ --out runs/small --preset small --steps 3500 --compile
python -I chat.py runs/small --stats                    # talk to it
python -I bench.py                                      # tokens/s on your machine
```

`train.py` resumes from `runs/<name>/last.pt` if you run the same command again. It writes `best.pt`, which
has the lowest validation loss and is stored in fp16, plus `log.jsonl` and a copy of the tokenizer.

Useful options:

- `train.py --bf16`: bfloat16 matmuls. This is a big speedup on x86 CPUs with AMX or AVX512-BF16. Don't use
  it on an M1. The scan itself always runs in float32.
- `train.py --compile`: about 1.4× faster on CPU. The first step takes about a minute.
- `train.py --max-minutes 60`: stop after a time budget.
- `train.py --loss-on assistant`: learn only from the assistant's replies. The default also learns from user
  turns, which gives a model trained from scratch more signal.
- `chat.py --int8`: dynamic int8 weights. The model is 4× smaller in memory, but tok/s depends on the CPU (see
  below).
- `chat.py --say "Hi" --say "What should I cook?"`: a scripted multi-turn conversation.

The chat keeps the whole conversation in the recurrent state. A new message only costs its own tokens, and
the history is never re-read. `/reset` clears it.

## On an M1 MacBook Air

Everything runs on the CPU with the default PyTorch install:

```bash
python -I train.py --data data/ --out runs/small --preset small --steps 3500 --compile --threads 4
python -I chat.py runs/small --stats --threads 4
```

On an M1, use 4 threads because it has 4 performance cores. Leave off `--bf16`. `--device mps` (the Mac GPU)
is not supported yet.

## A chatbot in about 20 minutes on a CPU

Training on short conversations is the fastest way to get a model that holds a simple multi-turn chat:

```bash
python -I prepare_data.py --out data_chat/ --max-conv-tokens 512 --everyday-repeat 6     # 6.9M tokens
python -I train.py --data data_chat/ --out runs/chat-tiny --preset tiny --seq-len 512 --batch 16 \
    --steps 100000 --max-minutes 21 --time-schedule --lr 3e-3 --warmup 50 --compile   # add --bf16 on AMX CPUs
```

`--time-schedule` decays the learning rate over the time budget, so the model is fully annealed when time runs
out, whatever the speed of the machine.

## Reasoning stage

`reasoning.py` generates step-by-step problems with code, so every worked solution is correct and every
answer can be checked. The tasks are column addition and subtraction, 2-digit × 1-digit multiplication,
comparing numbers, 2–3 step word problems, a word problem with a follow-up turn that builds on the first
answer, "A is taller than B" ordering puzzles, and counting letters in a word. Each solution ends with
`Answer: <x>`. `gen` mixes these problems into the chat data so the model doesn't forget how to chat, and
`eval` measures exact-match accuracy per task on fresh problems.

```bash
python -I reasoning.py gen --out data_reason/ --n 60000 --chat-data data_chat/
python -I reasoning.py eval runs/chat-tiny --n 50                     # before
python -I train.py --data data_reason/ --out runs/reason-tiny --init runs/chat-tiny/best.pt \
    --seq-len 512 --batch 16 --steps 100000 --max-minutes 40 --time-schedule --lr 2e-3 --warmup 50 --compile
python -I reasoning.py eval runs/reason-tiny --n 50                   # after
```

These are narrow, learnable skills, not general reasoning. A few-million-parameter model can learn
procedures like these. It will not learn to solve new kinds of problems on its own.

## Results

### Demo chat model (`runs/demo-tiny/`, 4.9M parameters, 21 minutes of CPU training)

It was trained with the 20-minute recipe above on a 4-core cloud Xeon (bf16 + `torch.compile`, ~7,800 tokens/s),
for 1,127 steps and 9.2M tokens. Validation loss fell from 9.1 to 2.74. On assistant tokens alone it reached
3.21, which is perplexity 24.7.

```bash
python -I chat.py runs/demo-tiny --stats
```

What it can and can't do, from scripted conversations at temperature 0.7:

- It always keeps the format. It greets ("Hello! How can I help you today?"), answers in turn and stops on its own.
- Sometimes it stays on topic for a turn. Asked "What's a good recipe for dinner tonight?" it said "One popular
  option is a pasta dish. It's easy to make and delicious."
- Usually the content drifts. Asked for running tips, it talked about dog food and yoga mattresses. It also
  doesn't track facts across turns. Twenty minutes on a CPU buys fluency, not knowledge.

Expect replies to improve with more training (`--preset small` for a few hours) and the `base` preset.

### 10M model (`runs/demo-10m/`, 10.2M parameters, 40 minutes of CPU training)

This model is 320 wide × 7 layers, trained from scratch on the same short-conversation data as `demo-tiny`. It
was trained in four back-to-back rounds of 5, 5, 10 and 20 minutes. Each round resumed from the previous one
(`train.py` continues from `last.pt`), so every round started a new learning-rate cycle. The first three rounds
ran without `--compile` (~3,500 tok/s) and the last round with it (~5,000 tok/s):

```bash
python -I train.py --data data_chat/ --out runs/chat-10m --dim 320 --layers 7 --seq-len 512 --batch 8 \
    --steps 100000 --max-minutes 5 --time-schedule --lr 3e-3 --warmup 20 --bf16 --threads 4
# then the same command again with --lr 2e-3 and --max-minutes 5, 10, and 20 (the last with --compile)
```

| | `demo-tiny` (4.9M) | `demo-10m` (10.2M) |
|---|---|---|
| Training time | 21 min | 40 min |
| Steps / tokens | 1,127 / 9.2M | 2,260 / 9.3M |
| Val loss (all tokens) | 2.74 | **2.64** |
| Val loss (assistant tokens), perplexity | 3.21, 24.7 | **3.03, 20.7** |

How the val loss moved in each round: after 1 minute, 6.86 (a separate test run). Then 4.55 after 5 minutes,
3.90 after 10, 3.24 after 20 and 2.64 after 40. When `demo-tiny` had seen the same 4M tokens, its loss was
about the same as this model's. The bigger model wins on loss per token, but trains half as fast per minute.

From a scripted conversation (temperature 0.7, seed 1):

> **user:** What should I cook for dinner?
> **assistant:** On a rainy day, it's best to start with high-quality food, nuts, and nutritional. …
> **user:** Thanks! How long does it take?
> **assistant:** You can usually go wrong with a few minutes, but make sure to wear it at least once. …

It stays on the topic of food more often than `demo-tiny`, and it answers the follow-up "How long does it take?"
with times ("a few minutes", "30 minutes"), so it carries the topic from one turn into the next. The sentences
still don't hold together, and it mixes in unrelated words like "wear" and "chair".

### Speed: minGRU vs a same-size Transformer (`bench.py --compare`)

These numbers are from the same 4-core cloud Xeon, fp32 PyTorch, generating one token at a time (batch 1):

| Model | Params | Prompt reading | Gen. @0 | @1,024 | @4,096 | @16,384 | Memory kept @16,384 |
|---|---|---|---|---|---|---|---|
| minGRU tiny | 4.9M | 11,230 tok/s | 797 | 584 | 632 | 703 | 0.02 MB |
| Transformer tiny | 4.7M | 20,728 tok/s | 502 | 390 | 295 | 93 | 129 MB |
| minGRU small | 12.5M | 4,468 tok/s | 380 | 350 | 362 | 431 | 0.04 MB |
| Transformer small | 12.0M | 10,600 tok/s | 342 | 195 | 97 | 42 | 290 MB |

- **Generating:** minGRU stays flat as the conversation grows. The Transformer slows by 5–8× by 16K tokens
  because it re-reads its KV cache for every token, and that cache grows to hundreds of MB.
- **Reading a prompt:** the Transformer is about 2× faster, because one big attention matmul beats minGRU's
  log-space scan in eager PyTorch.
- **Training speed:** inconclusive on this VM. Repeated runs of the same micro-benchmark varied by 2–5×, so
  those numbers are left out. Run `python -I bench.py --compare --train` on your own machine.

### Reasoning stage (`runs/demo-reason-tiny/`)

`demo-tiny` was fine-tuned for 22 minutes (918 steps, 7.5M tokens) on 59k generated reasoning problems mixed
with the chat data. Exact-match accuracy was measured on fresh problems with greedy decoding:

| Task | Before (20 per task) | After (50 per task) |
|---|---|---|
| add | 0% | 0% |
| sub | 0% | 0% |
| mul | 0% | 2% |
| compare | 0% | 28% |
| story | 0% | 0% |
| followup (2 turns) | 0% | 6% |
| order | 0% | 22% |
| count letters | 0% | 50% |
| **mean** | **0%** | **13.5%** |

The model learned the shape of every procedure but not the exact copying the procedures need. Asked for 601 + 935,
it writes "601 has digits 6, 0, 1. 589 has digits …", then column sums with the wrong digits. Asked to count the
r's in "strawberry", it spells the word correctly but marks the wrong letters. Two causes:
- A 4.9M-parameter recurrent state is lossy, so exact recall of a specific number from the question is the weak
  spot of pure recurrent models.
- The BPE tokenizer splits numbers inconsistently ("285" becomes "Ġ28" + "5").
The obvious next steps are an attention layer or a digit-level tokenizer, so the model can look back at the exact
digits. Chat still works for small talk, but asked conversationally ("How many r's…?" after "Hi") it doesn't
switch into the reasoning procedure.

### Experimental: Kuramoto Attention (`kuramoto.py`, `runs/demo-kuramoto-tiny/`)

We used two research agents to look for the most experimental architecture that could still be trained on this
CPU. The pick was *Kuramoto Attention: Synchronizing Self-Attention on the Torus* (J. Nunley,
[arXiv 2606.11585](https://arxiv.org/abs/2606.11585), June 2026):
- Every token is a set of phase oscillators.
- Attention is a Kuramoto synchronisation step that pulls each token's phases towards the circular mean of what it
  attends to.
- There are no LayerNorms.
- Logits measure how well the phases line up with per-word phase prototypes.
The paper reports parity with a Transformer at 5M parameters on character-level enwik8 and CodeParrot. It is
single-author and has no released code, so `kuramoto.py` is our reimplementation. The details the paper leaves
open are listed in the file's docstring. `selftest.py` checks the KV-cache path and the paper's Lemma 2.

```bash
python -I train.py --arch kuramoto --data data_chat/ --out runs/kura-tiny --preset tiny --mlp-mult 2.5 \
    --seq-len 512 --batch 16 --steps 100000 --max-minutes 21 --time-schedule --lr 3e-3 --warmup 50 --compile
python -I chat.py runs/demo-kuramoto-tiny
```

Both models used the same data, tokenizer and settings, and both got 21 minutes on the same CPU:

| | minGRU (`demo-tiny`) | Kuramoto (`demo-kuramoto-tiny`) |
|---|---|---|
| Parameters | 4.9M | 4.9M |
| Training speed | ~7,800 tok/s | ~7,700 tok/s |
| Steps / tokens | 1,127 / 9.2M | 1,161 / 9.5M |
| Val loss (all tokens) | **2.74** | 3.22 |
| Val loss (assistant tokens), perplexity | **3.21**, 24.7 | 3.74, 42.2 |
| Chatting | keeps the format, drifts | keeps the format, drifts more |

In this short, subword-level run, Kuramoto trails minGRU by 0.5 nats. It was behind at every evaluation, and the
gap narrowed slowly (0.27 at step 300, 0.48 at the end). This doesn't refute the paper:
- Its result is at character level after 50 epochs, while this is one pass over 9M BPE tokens.
- Several details here are our guesses.
- It needed 10× learning rates on the phases to learn at all in a short run. At the paper's 1e-3, phases move
  ~0.001 rad per step.

### Experimental: does a learned value function speed up learning from experience? (`valuerl.py`)

This tests a hypothesis about what SSI (Safe Superintelligence) is working on. SSI publishes no papers, so the
hypothesis comes from Ilya Sutskever's public interview (Dwarkesh Patel podcast, November 2025):
- Today's RL grades only the final answer and spreads that one score over every step.
- People instead use a value function that tells them mid-task whether things are going well.
- In his words, "anything you can do with a value function, you can do without, just more slowly."

The experiment starts from `demo-reason-tiny`. The model attempts fresh generated problems, gets only
right/wrong feedback, and updates after every 96 attempts (24 problems × 4 tries). There are three arms with
the same attempt budget:
- **Final answer only:** GRPO-style. Every token gets the attempt's reward minus the mean reward of its group.
- **Value function, step by step:** a linear value head on the hidden state predicts after every token whether
  the answer will be right. It is trained online on the outcomes. Tokens get credit when the predicted chance
  of success rises and blame when it falls (GAE, λ = 0.95).
- **Value function, whole answer:** the same head as a baseline, but with λ = 1, so each token's credit is the
  final reward minus the value predicted at that token.

All arms use lr 3e-5, temperature 0.8 and a KL penalty of 0.05 to the starting model. Greedy accuracy is measured
on the same 200 fresh problems (25 per task):

```bash
python -I valuerl.py --init runs/demo-reason-tiny --arm outcome --out runs/rl-outcome --attempts 6000 --eval-every 1500
python -I valuerl.py --init runs/demo-reason-tiny --arm value --lam 0.95 --out runs/rl-value-td --attempts 6000 --eval-every 1500
python -I valuerl.py --init runs/demo-reason-tiny --arm value --lam 1.0 --out runs/rl-value-mc --attempts 6000 --eval-every 1500
```

| Attempts | Final answer only | Value function, step by step | Value function, whole answer |
|---|---|---|---|
| 0 | 12.0% | 12.0% | 12.0% |
| ~1,500 | **18.5%** | 16.0% | 10.0% |
| ~3,000 | **15.5%** | 13.0% | 12.5% |
| ~4,500 | **17.0%** | 13.5% | 12.0% |
| ~6,000 | **19.0%** | (stopped) | 13.0% |

Final per-task accuracy, from 25 problems each:

| | add | sub | mul | compare | story | followup | order | count |
|---|---|---|---|---|---|---|---|---|
| Start | 0 | 0 | 8 | 32 | 0 | 8 | 20 | 28 |
| Final answer only (6,048) | 0 | 0 | 16 | 32 | 4 | 8 | 28 | 64 |
| Step by step (4,512) | 0 | 0 | 0 | 12 | 0 | 4 | 32 | 60 |
| Whole answer (6,048) | 0 | 0 | 0 | 16 | 0 | 8 | 20 | 60 |

In this run the value function did not make learning faster. Grading only the final answer led at every
checkpoint, and it is the only arm that improved without losing other skills. The value-function arms raised
letter counting (the task the model was already best at) and gave up comparison and multiplication.

The likely reason is that the value function has nothing to read:
- It is a probe on the model's own hidden state, so it can only report what the model already notices.
- This model can't copy digits from the question, so it can't tell when it has copied them wrong.
- Over the run, the value head's loss was worse than always guessing the batch's average success rate (0.43 vs
  0.36). It pulled slightly ahead only in the last updates.

This matches published results. [VinePPO](https://arxiv.org/abs/2410.01679) (ICML 2025) found that PPO's
learned value network barely beats random at ranking reasoning steps. Replacing it with Monte Carlo estimates,
from rerunning the model from intermediate steps, worked better. So the result says little about Ilya's claim
itself, which is about people and large models. It does show that a learned value function on a tiny model is
not where the gain comes from.

Caveats:
- This is one seed.
- 25 problems per task means about ±2–3 points of noise on the mean.
- The step-by-step arm was stopped at 4,512 attempts.
- Two runs were killed by out-of-memory once and restarted from scratch. The training step is now
  micro-batched, and its gradients match the full-batch step to rounding error.

A first attempt used lr 1e-4, temperature 1.0 and no KL penalty, and it failed in every arm. Training reward
fell from about 0.2 to 0.01–0.02, and accuracy stayed at 12–12.5% after 2,000 attempts while the model piled
into letter counting.

### Experimental: a hybrid "super" architecture (`hybrid.py`)

This model combines the pieces from the research above that each fix a known weak spot of small recurrent models:

| Piece | What it adds | Source |
|---|---|---|
| minGRU blocks | parallel training, fixed-size state while chatting | Feng et al. 2024 |
| 1 sliding-window attention block per 4 | learned recall of the last `window` tokens, with a capped cache | Jamba, Samba |
| Engram-style n-gram memory | hashed embeddings of the last 2 and 3 tokens, gated by the hidden state | DeepSeek, arXiv 2601.07372 |
| n-gram copy head | the token that followed the last occurrence of the last 1–3 tokens, gated | hard-wired induction head; Akyürek et al. 2024 |

`selftest.py` checks that its chat path matches its training path, with a window shorter than the sequence. It
also checks that the copy head finds the right tokens.

```bash
python -I train.py --arch hybrid --data data_chat/ --out runs/super-5m --dim 192 --layers 6 --seq-len 512 \
    --batch 8 --steps 100000 --max-minutes 1 --time-schedule --lr 3e-3 --warmup 10 --bf16 --threads 4
```

First result: 1 minute of training at 5M parameters, against a plain minGRU of the same size and settings.

| | Plain minGRU (256 × 4) | Hybrid (192 × 6) |
|---|---|---|
| Parameters | 4.86M | 4.98M, 1.0M of them in the n-gram memory |
| Training speed | ~7,000 tok/s | ~6,600 tok/s |
| Steps in 1 minute | 101 | 96 |
| Val loss | **5.78** | 5.88 |

After one minute the hybrid is 0.1 behind. That's too short to judge it: neither model can talk yet, and the
pieces that help recall only matter once there is something worth recalling. It's also narrower (192 vs 256),
because its memory table takes a fifth of the parameters. The real test is a 40-minute race that adds each piece
one at a time.

After 5 minutes (fresh runs, same settings, `--warmup 20`) the hybrid is clearly ahead:

| After 5 minutes | Plain minGRU 5M | Hybrid 5M | Plain minGRU 10M (from above) |
|---|---|---|---|
| Steps | 452 | 404 | 251 |
| Val loss | 3.98 | **3.75** | 4.55 |
| Val loss (assistant tokens) | 4.59 | **4.30** | 5.18 |

It is ahead by 0.23 despite 11% fewer steps, and it is ahead at every evaluation from step 100 onward. In
conversation both models still keep the format and drift in content. We don't yet know which piece gives the gain;
that needs runs with one piece removed at a time.

Continued for 5 more minutes (resumed at lr 2e-3, as with the 10M model), the gap grew:

| After 10 minutes | Plain minGRU 5M | Hybrid 5M | Plain minGRU 10M (from above) |
|---|---|---|---|
| Steps | 873 | 807 | 503 |
| Val loss | 3.48 | **3.14** | 3.90 |
| Val loss (assistant tokens) | 4.03 | **3.59** | 4.52 |

At 10 minutes, the 5M hybrid is ahead of the 10M minGRU at 20 minutes (3.24). In both seeds it answered "Thanks!"
with "You're welcome!", but its content still drifts.

After 20 minutes (one more 10-minute round, hybrid only; `runs/demo-hybrid-5m/`):

| | Hybrid 5M, 20 min | minGRU 10M, 20 min | minGRU 10M, 40 min (`demo-10m`) | minGRU 4.9M, 21 min (`demo-tiny`) |
|---|---|---|---|---|
| Val loss | **2.62** | 3.24 | 2.64 | 2.74 |
| Val loss (assistant tokens), perplexity | **2.97, 19.5** | 3.75, 42.6 | 3.03, 20.7 | 3.21, 24.7 |

The 5M hybrid at 20 minutes beats the 10M minGRU at 40 minutes. Its replies stay closer to the topic ("A classic
tasty and is a popular dish where you get oatmeal. Would you like to know more about it?", "a simple recipe for
the week… a fruit salad"), but they still drift ("a first aid kit", "gloves"). The runs aren't perfectly matched:
the 10M's last round used `--compile` and the demo was a single compiled run. The gap is still large.

How much does the trained hybrid rely on its n-gram parts? We switched each part off at evaluation time, without
retraining, and measured val loss on 48 windows (24.6k tokens):

| | Val loss |
|---|---|
| Full hybrid | 2.66 |
| Copy head off | 3.01 (+0.35) |
| N-gram memory off | 3.34 (+0.68) |
| Both off | 3.82 (+1.15) |

The memory gate is fully open (mean 1.00). The copy head's gates are open 0.45, 0.48 and 0.62 for matches of 1, 2
and 3 tokens: the longer the match, the more the model trusts it. Switching a part off overstates how much it
matters, because a model trained without it would have learned to compensate. Runs that retrain without each part
are still needed. But the trained model clearly routes much of its prediction through the n-gram lookups.
