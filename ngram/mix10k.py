#!/usr/bin/env python3
"""N-gram + ~10K-parameter network: does a tiny learned mixer beat Kneser-Ney alone?

The network sees the last 8 bytes and how confident each n-gram order is (never the answer), and outputs
(a) weights over the n-gram's order-0..N predictions and (b) its own next-byte guess, mixed in too.
It is trained on documents the n-gram did NOT count, so the n-gram's confidence there is honest.

  python -I mix10k.py --model runs/code6.pkl --data msdata/count_code.jsonl --skip-bytes 8000000 \
      --heldout msdata/heldout_code.jsonl
"""
import argparse, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram

CTX = 8


def order_probs(model, doc):
    """For each byte of doc: p after each order 0..N (target-dependent, used only in the loss),
    plus target-independent confidence features per order and the previous CTX bytes."""
    N = model.order
    hist = ngram.BOUNDARY * max(N - 1, CTX)
    P, feats, ctxs = [], [], []
    for b in doc:
        p = 1.0 / 256
        ps, fs = [p], []
        for k in range(1, N + 1):
            h = hist[len(hist) - (k - 1):]
            e = model.ctx[k].get(h)
            if e is None:
                fs += [0.0, 0.0]
            else:
                total, gamma = e
                c = model.counts[k].get(h + bytes((b,)), 0)
                p = ((c - model.discounts[k][min(c, 3) - 1]) if c else 0.0) / total + gamma * p
                fs += [math.log1p(total) / 10, gamma]
            ps.append(p)
        P.append(ps); feats.append(fs); ctxs.append(list(hist[-CTX:]))
        hist = hist[1:] + bytes((b,))
    return P, feats, ctxs


def dataset(model, docs):
    P, Fe, C, Y = [], [], [], []
    for d in docs:
        p, f, c = order_probs(model, d)
        P += p; Fe += f; C += c; Y += list(d)
    return (torch.tensor(P, dtype=torch.float64), torch.tensor(Fe, dtype=torch.float32),
            torch.tensor(C, dtype=torch.long), torch.tensor(Y, dtype=torch.long))


class Mixer(nn.Module):
    def __init__(self, n_orders, emb=6, hidden=24):
        super().__init__()
        self.emb = nn.Embedding(256, emb)
        self.hid = nn.Linear(CTX * emb + 2 * (n_orders - 1), hidden)
        self.gate = nn.Linear(hidden, n_orders + 1)   # weights: orders 0..N, plus the network itself
        self.out = nn.Linear(hidden, 256)             # the network's own next-byte guess

    def forward(self, ctx, feats, P, y):
        h = torch.tanh(self.hid(torch.cat([self.emb(ctx).flatten(1), feats], 1)))
        w = F.softmax(self.gate(h), 1).double()
        net_p = F.softmax(self.out(h), 1).gather(1, y[:, None]).squeeze(1).double()
        mix = (w[:, :-1] * P).sum(1) + w[:, -1] * net_p
        return -torch.log2(mix)  # bits per byte, per position


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="training .jsonl; the first --skip-bytes were counted by the n-gram")
    ap.add_argument("--skip-bytes", type=int, required=True)
    ap.add_argument("--train-bytes", type=int, default=1_000_000)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    model = ngram.load(a.model)

    train_docs, seen, got = [], 0, 0
    for d in ngram.read_docs([a.data]):
        start, seen = seen, seen + len(d) + 1
        if start < a.skip_bytes:  # counted (or partly counted) by the n-gram: skip
            continue
        train_docs.append(d); got += len(d)
        if got >= a.train_bytes:
            break
    test_docs = list(ngram.read_docs([a.heldout]))
    tr, te = dataset(model, train_docs), dataset(model, test_docs)
    print(f"features: {len(tr[3]):,} train bytes, {len(te[3]):,} held-out bytes ({time.time() - t0:.0f}s)", flush=True)

    net = Mixer(model.order + 1)
    print(f"network parameters: {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    n = len(tr[3])
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            loss = net(tr[2][idx], tr[1][idx], tr[0][idx], tr[3][idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            test_bits = net(te[2], te[1], te[0], te[3]).mean().item()
        print(f"epoch {ep + 1}: held-out {test_bits:.4f} bits/byte ({time.time() - t0:.0f}s)", flush=True)

    ngram_only = (-torch.log2(te[0][:, -1])).mean().item()
    print(f"\nheld-out code, {len(te[3]):,} bytes")
    print(f"  n-gram alone (order {model.order}):  {ngram_only:.4f} bits/byte")
    print(f"  n-gram + network:        {test_bits:.4f} bits/byte  ({(test_bits / ngram_only - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()
