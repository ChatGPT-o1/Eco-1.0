"""Does a learned value function make learning from experience faster? (a test of an SSI-inspired hypothesis)

Ilya Sutskever (Dwarkesh Patel interview, Nov 2025) argued that today's RL grades only the final answer and
spreads that one score over every step, that humans instead rely on a value function ("modulated by emotions")
that says mid-task whether things are going well, and that "anything you can do with a value function, you can
do without, just more slowly". This script tests that last claim at toy scale.

Setup: start from the reasoning model (runs/demo-reason-tiny). The model "works on the job": it attempts
generated problems from reasoning.py, gets only right/wrong feedback, and updates itself after every batch of
attempts. Two arms, identical except for how credit is assigned:

  outcome : GRPO-style. G attempts per problem; every token of an attempt gets advantage r - mean(r of its
            group). One grade at the end, spread evenly over the whole answer.
  value   : a value head (one linear layer on the hidden state, the "emotion" signal) predicts, after every
            token, the probability the final answer will be right. It is trained online on the outcomes, and
            tokens get per-step advantages from it (GAE: delta_t = V_{t+1} - V_t, final V = r). Steps where
            the predicted chance of success rose get credit; steps where it fell get blamed.

Both arms see the same number of attempts. We record greedy accuracy on a fixed set of fresh problems as a
function of attempts used: the sample-efficiency curve.

  python -I valuerl.py --init runs/demo-reason-tiny --arm outcome --out runs/rl-outcome
  python -I valuerl.py --init runs/demo-reason-tiny --arm value   --out runs/rl-value
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatformat import ChatTokenizer  # noqa: E402
from model import load_checkpoint  # noqa: E402
from reasoning import ANSWER_RE, TASKS, make_conversation  # noqa: E402


def problem(task: str, r: random.Random, tok: ChatTokenizer):
    """Prompt ids (everything before the final assistant reply, earlier turns use the correct answers), gold."""
    msgs, gold = make_conversation(task, r)
    ids = [tok.bos]
    for m in msgs[:-1]:
        ids += tok.encode_turn(m["role"], m["content"])
    return ids + [tok.ids["<|assistant|>"]], str(gold).lower()


def reward(text: str, gold: str) -> float:
    found = ANSWER_RE.findall(text)
    return float(bool(found) and found[-1].strip(".").lower() == gold)


def stack_states(states):
    """Concatenate per-sequence minGRU states (list over sequences of list over layers) along the batch."""
    out = []
    for layer in zip(*states):
        out.append(tuple(None if t[0] is None else torch.cat(t, 0) for t in zip(*layer)))
    return out


def token_logp(head, hidden, targets, chunk=32):
    """log p(targets) from final hidden states, a few positions at a time. Under autograd each chunk is
    checkpointed, so the (batch, positions, vocab) logits are never all kept in memory for the backward pass."""
    def f(h, y):
        return torch.log_softmax(head(h).float(), -1).gather(-1, y[..., None]).squeeze(-1)
    out = []
    for s in range(0, hidden.shape[1], chunk):
        h, y = hidden[:, s:s + chunk], targets[:, s:s + chunk]
        out.append(checkpoint(f, h, y, use_reentrant=False) if torch.is_grad_enabled() else f(h, y))
    return torch.cat(out, 1)


@torch.no_grad()
def generate(model, prompts, end_id, max_new, temperature):
    """Batched sampling with the recurrent state (temperature 0 = greedy). Returns completions (with <|end|>)."""
    states, logits = [], []
    for p in prompts:  # prefill one by one (prompts differ in length), then step all together
        lg, st = model(torch.tensor([p]), None, last_only=True)
        states.append(st)
        logits.append(lg[:, -1])
    state, logits = stack_states(states), torch.cat(logits, 0)
    B = len(prompts)
    outs = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool)
    for _ in range(max_new):
        if temperature > 0:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(1)
        else:
            nxt = logits.argmax(-1)
        for i in range(B):
            if not done[i]:
                outs[i].append(int(nxt[i]))
        done |= nxt == end_id
        if done.all():
            break
        lg, state = model(nxt[:, None], state, last_only=True)
        logits = lg[:, -1]
    return outs


@torch.no_grad()
def evaluate(model, tok, eval_set, max_new):
    model.eval()
    outs = generate(model, [p for p, _, _ in eval_set], tok.end, max_new, 0.0)
    per = {}
    for (p, gold, task), o in zip(eval_set, outs):
        per.setdefault(task, []).append(reward(tok.decode(o), gold))
    model.train()
    acc = {t: sum(v) / len(v) for t, v in per.items()}
    return sum(acc.values()) / len(acc), acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="runs/demo-reason-tiny")
    ap.add_argument("--arm", choices=["outcome", "value"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--attempts", type=int, default=20000, help="total attempts (the experience budget)")
    ap.add_argument("--problems", type=int, default=24, help="problems per update")
    ap.add_argument("--group", type=int, default=4, help="attempts per problem")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl", type=float, default=0.05, help="penalty for drifting from the starting model")
    ap.add_argument("--value-lr-mult", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=0.95, help="GAE lambda for the value arm")
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument("--micro", type=int, default=24, help="sequences per forward/backward chunk (memory only)")
    ap.add_argument("--eval-n", type=int, default=25, help="eval problems per task")
    ap.add_argument("--eval-every", type=int, default=2000, help="attempts between evals")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    path = os.path.join(args.init, "best.pt") if os.path.isdir(args.init) else args.init
    model, ck = load_checkpoint(path)
    tok = ChatTokenizer(os.path.join(os.path.dirname(path), "tokenizer.json"))
    model.train()
    ref = None
    if args.kl > 0:  # frozen copy of the starting model, to keep updates from drifting into worse behaviour
        ref, _ = load_checkpoint(path)
        ref.eval().requires_grad_(False)
    value_head = nn.Linear(ck["config"]["dim"], 1)
    nn.init.zeros_(value_head.weight)
    nn.init.zeros_(value_head.bias)
    groups = [{"params": model.parameters(), "lr": args.lr}]
    if args.arm == "value":
        groups.append({"params": value_head.parameters(), "lr": args.lr * args.value_lr_mult})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)

    er = random.Random(10_000)  # the same fixed eval problems for both arms, disjoint seed from training
    eval_set = [(*problem(t, er, tok), t) for t in args.tasks for _ in range(args.eval_n)]
    rng = random.Random(args.seed)
    log = open(os.path.join(args.out, "log.jsonl"), "w")

    def record(attempts, extra):
        mean, acc = evaluate(model, tok, eval_set, args.max_new)
        rec = dict(attempts=attempts, eval_acc=mean, per_task=acc, minutes=(time.time() - t0) / 60, **extra)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"== attempts {attempts:6d}  eval acc {100 * mean:5.1f}%  " +
              " ".join(f"{t}:{100 * a:.0f}" for t, a in acc.items()), flush=True)
        return mean

    t0 = time.time()
    record(0, {})
    attempts, it, next_eval = 0, 0, args.eval_every
    while attempts < args.attempts:
        it += 1
        probs = [problem(rng.choice(args.tasks), rng, tok) for _ in range(args.problems)]
        prompts = [p for p, _ in probs for _ in range(args.group)]
        golds = [g for _, g in probs for _ in range(args.group)]
        model.eval()
        outs = generate(model, prompts, tok.end, args.max_new, args.temperature)
        model.train()
        rewards = torch.tensor([reward(tok.decode(o), g) for o, g in zip(outs, golds)])
        attempts += len(prompts)

        # Teacher-forced pass over prompt + completion, in micro-batches of sequences. Every loss term is a sum over
        # tokens divided by the same total, so gradients from the micro-batches just add up to the full-batch ones.
        seqs = [p + o for p, o in zip(prompts, outs)]
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), tok.end, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        inp, tgt = x[:, :-1], x[:, 1:]
        mask = torch.zeros(inp.shape)
        for i, (p, o) in enumerate(zip(prompts, outs)):
            mask[i, len(p) - 1:len(p) - 1 + len(o)] = 1.0
        n_tok = mask.sum()

        if args.arm == "outcome":
            r = rewards.view(args.problems, args.group)
            adv_seq = (r - r.mean(1, keepdim=True)).view(-1)
            adv = adv_seq[:, None].expand_as(mask) * mask
            v_mean = float("nan")
        else:
            with torch.no_grad():  # values V_t before each token, from the current value head
                v = torch.cat([torch.sigmoid(value_head(model(inp[c:c + args.micro], return_hidden=True)[0].float()))
                               .squeeze(-1) for c in range(0, len(seqs), args.micro)])
                adv = torch.zeros_like(mask)
                for i, (p, o) in enumerate(zip(prompts, outs)):
                    s, n = len(p) - 1, len(o)
                    vals = torch.cat([v[i, s:s + n], rewards[i:i + 1]])     # V_0..V_{n-1}, then terminal r
                    delta = vals[1:] - vals[:-1]
                    g = 0.0
                    for t in range(n - 1, -1, -1):
                        g = delta[t] + args.lam * g
                        adv[i, s + t] = g
            v_mean = float((v * mask).sum() / n_tok)
        nz = adv[mask.bool()]
        if nz.numel() and nz.std() > 0:
            adv = adv / (nz.std() + 1e-6)

        opt.zero_grad(set_to_none=True)
        pg_tot = v_tot = kl_tot = 0.0
        for c in range(0, len(seqs), args.micro):
            sl = slice(c, c + args.micro)
            m = mask[sl]
            hidden, _ = model(inp[sl], return_hidden=True)
            logp = token_logp(model.head, hidden, tgt[sl])
            pg = -(adv[sl] * logp * m).sum() / n_tok
            loss = pg
            if args.arm == "value":
                v_logit = value_head(hidden.float()).squeeze(-1)
                target = rewards[sl, None].expand_as(v_logit)
                vl = (F.binary_cross_entropy_with_logits(v_logit, target, reduction="none") * m).sum() / n_tok
                loss = loss + args.value_coef * vl
                v_tot += float(vl)
            if ref is not None:
                with torch.no_grad():
                    ref_logp = token_logp(ref.head, ref(inp[sl], return_hidden=True)[0], tgt[sl])
                d = ref_logp - logp
                kl = ((d.exp() - d - 1) * m).sum() / n_tok
                loss = loss + args.kl * kl
                kl_tot += float(kl)
            loss.backward()
            pg_tot += float(pg)
        v_loss, kl = torch.tensor(v_tot), torch.tensor(kl_tot)
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(value_head.parameters()), 1.0)
        opt.step()

        if it % 5 == 0:
            print(f"it {it:4d} attempts {attempts:6d} train reward {rewards.mean():.3f} "
                  f"v_loss {float(v_loss):.3f} v_mean {v_mean:.3f} kl {float(kl):.4f} "
                  f"len {sum(map(len, outs)) / len(outs):.0f} {(time.time() - t0) / 60:.1f} min", flush=True)
        if attempts >= next_eval or attempts >= args.attempts:
            record(attempts, dict(train_reward=float(rewards.mean())))
            next_eval += args.eval_every
            sd = {k: v.detach().half() for k, v in model.state_dict().items() if k != "head.weight"}
            torch.save(dict(model=sd, config=ck["config"], step=it, value_head=value_head.state_dict(),
                            args=vars(args)), os.path.join(args.out, "best.pt"))
    import shutil
    shutil.copy(os.path.join(os.path.dirname(path), "tokenizer.json"), os.path.join(args.out, "tokenizer.json"))
    print(f"done: {attempts} attempts in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
