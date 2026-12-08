"""Chat with a trained minGRU model in the terminal.

  python -I chat.py runs/small                    interactive; /reset starts over, /quit exits
  python -I chat.py runs/small --int8             int8 weights (smaller; speed depends on the CPU)
  python -I chat.py runs/small --say "Hi" --say "What should I cook tonight?"   scripted multi-turn
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import ChatSession  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="run folder (uses best.pt, else last.pt) or a .pt file")
    ap.add_argument("--say", action="append", help="user message; repeat for several turns (no prompt shown)")
    ap.add_argument("--system", help="optional system message")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.15)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--stats", action="store_true", help="print tokens/s after each reply")
    args = ap.parse_args()

    chat = ChatSession(args.ckpt, int8=args.int8, threads=args.threads, seed=args.seed)
    chat.reset(args.system)
    cfg = chat.ckpt["config"]
    print(f"[minGRU chat: {cfg['dim']}d x {cfg['n_layers']} layers, {chat.n_params / 1e6:.1f}M params"
          + (", int8" if args.int8 else "") + "; /reset to start over, /quit to exit]")

    def write(s):
        sys.stdout.write(s)
        sys.stdout.flush()

    def turn(text):
        write("assistant: ")
        t = time.time()
        before = chat.tokens_seen
        out = chat.reply(text, args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                         args.repetition_penalty, stream=write)
        dt = time.time() - t
        write("\n")
        if args.stats:
            n_out = len(chat.tok.encode(out))
            arch = chat.model.cfg.arch
            note = {"mingru": "state size unchanged", "hybrid": "attention cache capped at the window"}.get(
                arch, "KV cache grows with the conversation")
            print(f"[{n_out} tokens in {dt:.2f}s = {n_out / max(dt, 1e-9):.0f} tok/s; "
                  f"{chat.tokens_seen} tokens in conversation, {note}]")

    if args.say:
        for s in args.say:
            print(f"user: {s}")
            turn(s)
        return

    while True:
        try:
            text = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            chat.reset(args.system)
            print("[conversation reset]")
            continue
        turn(text)


if __name__ == "__main__":
    main()
