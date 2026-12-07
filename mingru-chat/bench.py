"""Measure generation speed (tokens/s) on this machine's CPU.

Speed doesn't depend on what the weights are, so by default this times randomly initialised models of each
preset; pass --ckpt to time a trained one. For each model it reports:
  prefill  : tokens/s when reading a prompt (parallel scan over 512 tokens)
  decode@0 : tokens/s generating one token at a time right after the start
  decode@N : the same after N tokens of conversation (shows that speed stays flat with context)

  python -I bench.py                      all presets, float32 and int8
  python -I bench.py --presets tiny small --threads 4
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import quantize_int8  # noqa: E402
from model import PRESETS, Config, build, load_checkpoint  # noqa: E402


@torch.inference_mode()
def decode_speed(model, state, n_tokens, vocab):
    tok = torch.randint(0, vocab, (1, 1))
    for _ in range(5):  # warm up
        model(tok, state, last_only=True)
    t = time.perf_counter()
    for _ in range(n_tokens):
        logits, state = model(tok, state, last_only=True)
        tok = logits[:, -1].argmax(-1, keepdim=True)
    return n_tokens / (time.perf_counter() - t)


@torch.inference_mode()
def prefill(model, n, vocab, chunk=512):
    state = None
    t = time.perf_counter()
    for i in range(0, n, chunk):
        _, state = model(torch.randint(0, vocab, (1, min(chunk, n - i))), state, last_only=True)
    return state, n / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--ckpt", help="time this checkpoint instead of the presets")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=200, help="tokens generated per measurement")
    ap.add_argument("--context", type=int, default=4096, help="N for decode@N")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-int8", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.ckpt:
        m, ck = load_checkpoint(args.ckpt)
        models = [(os.path.basename(args.ckpt), m, ck["config"]["vocab_size"])]
    else:
        models = [(p, build(Config(vocab_size=args.vocab, **PRESETS[p])).eval(), args.vocab) for p in args.presets]

    print(f"{platform.machine()} {platform.processor() or ''}, torch {torch.__version__}, "
          f"{torch.get_num_threads()} threads")
    print(f"{'model':10s} {'params':>8s} {'weights':>6s} {'prefill':>10s} {'decode@0':>10s} "
          f"{'decode@' + str(args.context):>12s}")
    for name, model, vocab in models:
        n_params = model.num_params()
        variants = [("fp32", model)] + ([] if args.no_int8 else [("int8", quantize_int8(model))])
        for kind, m in variants:
            _, pf = prefill(m, 512, vocab)
            d0 = decode_speed(m, None, args.tokens, vocab)
            state, _ = prefill(m, args.context, vocab)
            dn = decode_speed(m, state, args.tokens, vocab)
            print(f"{name:10s} {n_params / 1e6:7.1f}M {kind:>6s} {pf:9,.0f}/s {d0:9,.0f}/s {dn:11,.0f}/s",
                  flush=True)


if __name__ == "__main__":
    main()
