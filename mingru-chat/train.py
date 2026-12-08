"""Train the minGRU chat model on the files written by prepare_data.py.

Each training window starts at the beginning of a conversation (a <|bos|> token) with a fresh state, the
same way chat.py starts. Training uses the parallel scan, so every position of a window is computed at once.

Example (CPU):
  python -I train.py --data data/ --out runs/small --preset small --steps 3000
Resume by running the same command again: it continues from runs/small/last.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatformat import BOS, ChatTokenizer  # noqa: E402
from model import PRESETS, Config, build  # noqa: E402


class Windows:
    """Random windows of seq_len+1 tokens that start at a conversation start."""

    def __init__(self, prefix: str, seq_len: int, bos_id: int, seed: int):
        self.ids = np.memmap(prefix + ".bin", dtype=np.uint16, mode="r")
        self.mask = np.memmap(prefix + "_mask.bin", dtype=np.uint8, mode="r")
        self.seq_len = seq_len
        starts = np.flatnonzero(self.ids == bos_id)
        self.starts = starts[starts + seq_len + 1 <= len(self.ids)]
        if len(self.starts) == 0:
            raise ValueError(f"{prefix}.bin is shorter than one window of {seq_len + 1} tokens")
        self.rng = np.random.default_rng(seed)

    def batch(self, batch_size: int, starts=None):
        if starts is None:
            starts = self.rng.choice(self.starts, size=batch_size)
        n = self.seq_len + 1
        x = np.stack([self.ids[s:s + n] for s in starts]).astype(np.int64)
        m = np.stack([self.mask[s:s + n] for s in starts]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(m)


def lm_loss(model, x, m, loss_on: str, amp: bool):
    """model may be the torch.compile'd wrapper."""
    inp, tgt, tmask = x[:, :-1], x[:, 1:], m[:, 1:]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        logits, _ = model(inp)
    per_tok = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1),
                              reduction="none").view_as(tgt)
    asst = (per_tok * tmask).sum() / tmask.sum().clamp_min(1)
    all_ = per_tok.mean()
    return (asst if loss_on == "assistant" else all_), all_.detach(), asst.detach()


@torch.no_grad()
def evaluate(model, val: Windows, starts, batch_size, amp):
    model.eval()
    tot_all = tot_asst = 0.0
    chunks = [starts[i:i + batch_size] for i in range(0, len(starts), batch_size)]
    for c in chunks:
        x, m = val.batch(len(c), c)
        _, a, s = lm_loss(model, x, m, "all", amp)
        tot_all += a.item()
        tot_asst += s.item()
    model.train()
    return tot_all / len(chunks), tot_asst / len(chunks)


def lr_at(step, args, elapsed=0.0):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if args.time_schedule:  # anneal over the --max-minutes budget instead of over --steps
        t = min(1.0, elapsed / (args.max_minutes * 60))
    else:
        t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def save(path, model, cfg, step, args, extra=None, fp16=False):
    sd = {k: v.detach().cpu().to(torch.float16 if fp16 else torch.float32)
          for k, v in model.state_dict().items() if k != "head.weight"}
    obj = dict(model=sd, config=cfg.to_dict(), step=step, args=vars(args))
    if extra:
        obj.update(extra)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/small")
    ap.add_argument("--arch", default="mingru", choices=["mingru", "kuramoto", "hybrid"])
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--dim", type=int, help="override the preset")
    ap.add_argument("--layers", type=int, help="override the preset")
    ap.add_argument("--mlp-mult", type=float, help="override the MLP width multiplier")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--loss-on", default="all", choices=["all", "assistant"],
                    help="'all' learns from user turns too (more signal for a model trained from scratch)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop early after this long (0 = no limit)")
    ap.add_argument("--time-schedule", action="store_true",
                    help="decay the learning rate over --max-minutes (finishes annealed when time runs out)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (helps on CPUs with AVX512-BF16/AMX)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (~1.4x on CPU, slow first step)")
    ap.add_argument("--init", help="start from this checkpoint's weights (fine-tuning); its config wins over --preset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.time_schedule and not args.max_minutes:
        ap.error("--time-schedule needs --max-minutes")
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tok_path = os.path.join(args.data, "tokenizer.json")
    shutil.copy(tok_path, os.path.join(args.out, "tokenizer.json"))
    ct = ChatTokenizer(tok_path)

    preset = dict(PRESETS[args.preset])
    if args.dim:
        preset["dim"] = args.dim
    if args.layers:
        preset["n_layers"] = args.layers
    if args.mlp_mult:
        preset["mlp_mult"] = args.mlp_mult
    cfg = Config(arch=args.arch, vocab_size=ct.vocab_size, dropout=args.dropout, **preset)
    init = None
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        cfg = Config(**{**init["config"], "dropout": args.dropout})
        if cfg.vocab_size != ct.vocab_size:
            sys.exit(f"{args.init} was trained with a different tokenizer")
    model = build(cfg)

    # Phases (kuramoto) are angles: weight decay would pull them towards 0, so they are excluded.
    # Kuramoto: phases (radians) and the log-space scalars named "fast_*" get a 10x learning rate and no weight
    # decay. At the base rate a phase moves ~0.003 rad per step and barely learns in a short run.
    named = list(model.named_parameters())
    is_fast = lambda n: n.startswith("fast_") or "phase" in n  # noqa: E731
    decay = [p for n, p in named if p.dim() >= 2 and not is_fast(n)]
    no_decay = [p for n, p in named if p.dim() < 2 and not is_fast(n)]
    fast = [p for n, p in named if is_fast(n)]
    groups = [{"params": decay, "weight_decay": args.wd, "lr_mult": 1.0},
              {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
    if fast:
        groups.append({"params": fast, "weight_decay": 0.0, "lr_mult": 10.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))

    step = 0
    last = os.path.join(args.out, "last.pt")
    opt_path = os.path.join(args.out, "optim.pt")
    if os.path.exists(last) and os.path.exists(opt_path):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if Config(**ck["config"]).to_dict() != cfg.to_dict():
            sys.exit(f"{last} has a different model config; use another --out")
        model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
        if hasattr(model, "head"):
            model.head.weight = model.embed.weight
        opt.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=False))
        step = ck["step"]
        print(f"resumed from step {step}")

    if init is not None and step == 0:
        model.load_state_dict({k: v.float() for k, v in init["model"].items()}, strict=False)
        if hasattr(model, "head"):
            model.head.weight = model.embed.weight
        print(f"initialised from {args.init} (step {init['step']})")

    train = Windows(os.path.join(args.data, "train"), args.seq_len, ct.ids[BOS], args.seed + step)
    val = Windows(os.path.join(args.data, "val"), args.seq_len, ct.ids[BOS], 1234)
    eval_starts = np.random.default_rng(1234).choice(val.starts, size=min(args.eval_windows, len(val.starts)),
                                                     replace=False)

    n_params = model.num_params()
    tok_per_step = args.batch * args.seq_len
    print(f"model: {n_params / 1e6:.2f}M params {cfg.to_dict()}")
    print(f"train: {len(train.ids) / 1e6:.1f}M tokens, {len(train.starts)} window starts; "
          f"{tok_per_step} tokens/step, {args.steps} steps = {tok_per_step * args.steps / 1e6:.1f}M tokens")
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    fwd = torch.compile(model) if args.compile else model
    model.train()
    t0 = time.time()
    t_last, tok_since = time.time(), 0
    best = float("inf")
    while step < args.steps:
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step, args, time.time() - t0) * gparam.get("lr_mult", 1.0)
        x, m = train.batch(args.batch)
        loss, l_all, l_asst = lm_loss(fwd, x, m, args.loss_on, args.bf16)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        step += 1
        tok_since += tok_per_step

        if step % 10 == 0 or step == 1:
            dt = time.time() - t_last
            print(f"step {step:6d}  loss {l_all.item():.3f}  asst {l_asst.item():.3f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  gnorm {gnorm.item():.2f}  {tok_since / dt:,.0f} tok/s", flush=True)
            t_last, tok_since = time.time(), 0

        done = step >= args.steps or (args.max_minutes and time.time() - t0 > args.max_minutes * 60)
        if step % args.eval_every == 0 or done:
            v_all, v_asst = evaluate(fwd, val, eval_starts, args.batch, args.bf16)
            rec = dict(step=step, val_loss=v_all, val_asst_loss=v_asst, train_loss=l_all.item(),
                       minutes=(time.time() - t0) / 60)
            print(f"== eval step {step}: val loss {v_all:.3f} (assistant tokens {v_asst:.3f}, "
                  f"ppl {math.exp(v_asst):.1f})", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if v_asst < best:
                best = v_asst
                save(os.path.join(args.out, "best.pt"), model, cfg, step, args, dict(val=rec), fp16=True)
        if step % args.save_every == 0 or done:
            save(last, model, cfg, step, args)
            torch.save(opt.state_dict(), opt_path)
        if done:
            break
    print(f"done at step {step} in {(time.time() - t0) / 60:.1f} min; best val assistant loss {best:.3f}")


if __name__ == "__main__":
    main()
