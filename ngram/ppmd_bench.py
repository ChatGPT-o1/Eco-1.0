#!/usr/bin/env python3
"""Reference benchmark: PPMd (variant H, via pyppmd) bits per byte on the same held-out files as Coda 0.

Two settings: each file compressed on its own (no training), and each file compressed after a priming
prefix of training text, counting only the extra bits the file costs. Order and memory are configurable.

  python -I ppmd_bench.py --heldout msdata/heldout_code.jsonl --prime msdata/count_code.jsonl --prime-bytes 2000000
"""
import argparse, json, os, sys, time
import pyppmd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram


def size(data, order, mem):
    enc = pyppmd.Ppmd7Encoder(order, mem)
    return len(enc.encode(data) + enc.flush())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--prime", required=True)
    ap.add_argument("--prime-bytes", type=int, default=2_000_000)
    ap.add_argument("--order", type=int, default=8)
    ap.add_argument("--mem", type=int, default=256 << 20)
    a = ap.parse_args()
    docs = [json.loads(l)["text"].encode() for l in open(a.heldout, encoding="utf-8") if l.strip()]
    prefix, _ = ngram.build_stream([a.prime], a.prime_bytes)
    n = sum(len(d) for d in docs)
    t0 = time.time()
    alone = sum(size(d, a.order, a.mem) for d in docs) * 8 / n
    base = size(prefix, a.order, a.mem)
    primed = sum(size(prefix + b"\x00" + d, a.order, a.mem) - base for d in docs) * 8 / n
    print(f"PPMd order {a.order}, {len(docs)} held-out files, {n:,} bytes ({time.time() - t0:.0f}s)")
    print(f"  each file alone:                     {alone:.4f} bits/byte")
    print(f"  primed with {len(prefix) / 1e6:.0f} MB of training code:  {primed:.4f} bits/byte")


if __name__ == "__main__":
    main()
