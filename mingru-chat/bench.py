"""Measure speed on this machine's CPU, optionally against a same-size Transformer.

Speed doesn't depend on what the weights are, so by default this times randomly initialised models of each
preset; pass --ckpt to time a trained minGRU instead. For each model:
  prefill    tokens/s reading a 512-token prompt
  decode@N   tokens/s generating one token at a time after N tokens of conversation
  state@max  memory carried between tokens at the largest N (minGRU: fixed; Transformer: KV cache)

  python -I bench.py                                   minGRU presets, float32 and int8
  python -I bench.py --compare --presets tiny small    minGRU vs a Transformer of the same size
  python -I bench.py --compare --train --presets tiny  also training tokens/s at two sequence lengths
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import quantize_int8  # noqa: E402
from model import PRESETS, Config, build, load_checkpoint  # noqa: E402
from transformer_baseline import TransformerLM, state_bytes  # noqa: E402


@torch.inference_mode()
def decode_speed(model, state, n_tokens, vocab):
    tok = torch.randint(0, vocab, (1, 1))
    t = time.perf_counter()
    for _ in range(n_tokens):
        logits, state = model(tok, state, last_only=True)
        tok = logits[:, -1].argmax(-1, keepdim=True)
    return n_tokens / (time.perf_counter() - t), state


@torch.inference_mode()
def prefill(model, n, vocab, chunk=512):
    state = None
    t = time.perf_counter()
    for i in range(0, n, chunk):
        _, state = model(torch.randint(0, vocab, (1, min(chunk, n - i))), state, last_only=True)
    return state, n / max(time.perf_counter() - t, 1e-9)


def train_speed(model, vocab, seq_len, tokens=8192, reps=3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (max(1, tokens // seq_len), seq_len + 1))

    def step():
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, vocab), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()

    step()  # warm up
    t = time.perf_counter()
    for _ in range(reps):
        step()
    model.eval()
    return x[:, :-1].numel() * reps / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--ckpt", help="time this trained minGRU checkpoint instead of the presets")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=100, help="tokens generated per measurement")
    ap.add_argument("--contexts", type=int, nargs="+", default=[0, 1024, 4096, 16384])
    ap.add_argument("--compare", action="store_true", help="also time a Transformer of the same size")
    ap.add_argument("--train", action="store_true", help="also time training (forward + backward + AdamW)")
    ap.add_argument("--train-seq", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-int8", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    models = []  # (name, arch, model, vocab)
    if args.ckpt:
        m, ck = load_checkpoint(args.ckpt)
        models.append((os.path.basename(os.path.dirname(os.path.abspath(args.ckpt))) or args.ckpt, "minGRU", m,
                       ck["config"]["vocab_size"]))
    else:
        for p in args.presets:
            cfg = Config(vocab_size=args.vocab, **PRESETS[p])
            models.append((p, "minGRU", build(cfg).eval(), args.vocab))
            if args.compare:
                models.append((p, "Transformer", TransformerLM(cfg).eval(), args.vocab))

    ctxs = sorted(args.contexts)
    print(f"{platform.machine()} {platform.processor() or ''}, torch {torch.__version__}, "
          f"{torch.get_num_threads()} threads; decode = 1 token at a time, batch 1")
    head = f"{'preset':7s} {'model':12s} {'params':>7s} {'weights':>7s} {'prefill':>9s}"
    head += "".join(f" {'decode@' + str(c):>12s}" for c in ctxs) + f" {'state@' + str(ctxs[-1]):>13s}"
    print(head)
    for name, arch, model, vocab in models:
        variants = [("fp32", model)]
        if not args.no_int8:
            variants.append(("int8", quantize_int8(model)))
        for kind, m in variants:
            _, pf = prefill(m, 512, vocab)
            row = f"{name:7s} {arch:12s} {model.num_params() / 1e6:6.1f}M {kind:>7s} {pf:8,.0f}/s"
            state, done = None, 0
            decode_speed(m, None, 5, vocab)  # warm up
            for c in ctxs:
                if c > done:
                    state, _ = prefill_from(m, state, c - done, vocab)
                    done = c
                speed, state = decode_speed(m, state, args.tokens, vocab)
                done += args.tokens
                row += f" {speed:10,.0f}/s"
            row += f" {state_bytes(state) / 2**20:10.2f} MB"
            print(row, flush=True)

    if args.train and not args.ckpt:
        print(f"\ntraining tokens/s (fp32, {8192} tokens per step)")
        print(f"{'preset':7s} {'model':12s}" + "".join(f" {'seq ' + str(s):>10s}" for s in args.train_seq))
        for name, arch, model, vocab in models:
            row = f"{name:7s} {arch:12s}"
            for s in args.train_seq:
                row += f" {train_speed(model, vocab, s):8,.0f}/s"
            print(row, flush=True)


@torch.inference_mode()
def prefill_from(model, state, n, vocab, chunk=512):
    for i in range(0, n, chunk):
        _, state = model(torch.randint(0, vocab, (1, min(chunk, n - i))), state, last_only=True)
    return state, None


if __name__ == "__main__":
    main()
