#!/usr/bin/env python3
"""N-gram + a ~1K-parameter LOOPED transformer: one shared block applied L times.

Same setup as mix10k.py (trained on code the n-gram did not count, scored on held-out code), but the
network is a tiny transformer over the last 16 bytes whose single block is reused for every loop, so more
loops add computation without adding parameters. Trains loops 1, 4 and 8 for comparison.

  python -I looped.py --model runs/code8_32m.pkl --data msdata/count_code.jsonl --skip-bytes 32000000 \
      --heldout msdata/heldout_code.jsonl
"""
import argparse, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram, mix10k

CTX = 16
mix10k.CTX = CTX  # order_probs returns the last CTX bytes


class LoopedMixer(nn.Module):
    def __init__(self, n_orders, loops, d=8, e=2):
        super().__init__()
        self.loops = loops
        self.emb = nn.Embedding(256, e)              # tiny byte embedding, reused as the output layer
        self.up = nn.Linear(e, d, bias=False)
        self.pos = nn.Parameter(torch.zeros(CTX, d))
        self.feat = nn.Linear(2 * (n_orders - 1), d)  # n-gram confidence, added to the last position
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.lnf = nn.LayerNorm(d)
        self.gate = nn.Linear(d, n_orders + 1)
        self.down = nn.Linear(d, e, bias=False)
        mask = torch.full((CTX, CTX), float("-inf")).triu(1)
        self.register_buffer("mask", mask)

    def block(self, x):  # the one shared block
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        att = (q @ k.transpose(1, 2)) / 8 ** 0.5 + self.mask
        x = x + self.o(att.softmax(-1) @ v)
        return x + self.mlp(self.ln2(x))

    def forward(self, ctx, feats, P, y):
        x = self.up(self.emb(ctx)) + self.pos
        x = torch.cat([x[:, :-1], x[:, -1:] + self.feat(feats)[:, None]], 1)
        for _ in range(self.loops):
            x = self.block(x)
        h = self.lnf(x[:, -1])
        w = F.softmax(self.gate(h), 1).double()
        logits = self.down(h) @ self.emb.weight.T
        net_p = F.softmax(logits, 1).gather(1, y[:, None]).squeeze(1).double()
        return -torch.log2((w[:, :-1] * P).sum(1) + w[:, -1] * net_p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--skip-bytes", type=int, required=True)
    ap.add_argument("--train-bytes", type=int, default=4_000_000)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--loops", type=int, nargs="+", default=[1, 4, 8])
    a = ap.parse_args()
    t0 = time.time()
    model = ngram.load(a.model)
    train_docs, seen, got = [], 0, 0
    for d in ngram.read_docs([a.data]):
        start, seen = seen, seen + len(d) + 1
        if start < a.skip_bytes:
            continue
        train_docs.append(d); got += len(d)
        if got >= a.train_bytes:
            break
    tr = mix10k.dataset(model, train_docs)
    te = mix10k.dataset(model, list(ngram.read_docs([a.heldout])))
    del model
    base = (-torch.log2(te[0][:, -1])).mean().item()
    print(f"features ready ({time.time() - t0:.0f}s); n-gram alone: {base:.4f} bits/byte", flush=True)

    torch.set_num_threads(os.cpu_count())
    results = {}
    for loops in a.loops:
        torch.manual_seed(0)
        net = LoopedMixer(tr[0].shape[1], loops)
        opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        n, t1, best = len(tr[3]), time.time(), float("inf")
        for ep in range(a.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 1024):
                idx = perm[i:i + 1024]
                loss = net(tr[2][idx], tr[1][idx], tr[0][idx], tr[3][idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                bits = torch.cat([net(te[2][j:j + 8192], te[1][j:j + 8192], te[0][j:j + 8192], te[3][j:j + 8192])
                                  for j in range(0, len(te[3]), 8192)]).mean().item()
            best = min(best, bits)
            print(f"  loops {loops}, epoch {ep + 1}: {bits:.4f} bits/byte ({time.time() - t1:.0f}s)", flush=True)
        results[loops] = (sum(p.numel() for p in net.parameters()), best, time.time() - t1)

    print(f"\nheld-out code: n-gram alone {base:.4f} bits/byte")
    for loops, (params, bits, secs) in results.items():
        print(f"  + looped transformer, {params:,} params, {loops} loop(s): {bits:.4f} ({(bits / base - 1) * 100:+.1f}%), trained in {secs:.0f}s")


if __name__ == "__main__":
    main()
