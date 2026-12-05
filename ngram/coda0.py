#!/usr/bin/env python3
"""Coda 0: a byte-level code predictor that combines the best ideas of existing n-gram work, in our own code.

Components (each predicts the next byte; a learned gate mixes them per position):
  global  interpolated modified Kneser-Ney n-gram over the training corpus (ngram.py; Chen & Goodman)
  cache   n-gram over the current file so far, absolute discounting
          (idea: Tu et al. 2014 "On the localness of software"; SLP-Core CacheModel; CACHECA)
  match   long-context matches in the corpus, 12 and 24 bytes, beyond the global order
          (idea: unbounded-order matching as in infini-gram and PPM; here approximated with hashed fixed lengths)
  mixer   small network that weights the components by their confidence, never seeing the answer
          (idea: SLP-Core's confidence-weighted mixing; learned here as in mix10k.py)

Reports held-out bits/byte for the global n-gram alone and for Coda 0 with each component added in turn.

  python -I coda0.py --model runs/code8.pkl --data msdata/count_code.jsonl --counted-bytes 8000000 \
      --heldout msdata/heldout_code.jsonl
"""
import argparse, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram

MATCH_LENS = (12, 24)
CACHE_ORDER = 8
CACHE_D = 0.75
CTX = 8


def build_match_tables(text, lens):
    """Per length L: hash(context of L bytes) -> total, hash(context + next byte) -> count."""
    tables = []
    for L in lens:
        tot, cnt = {}, {}
        for i in range(L, len(text)):
            ctx = text[i - L:i]
            h, g = hash(ctx), hash(ctx + text[i:i + 1])
            tot[h] = tot.get(h, 0) + 1
            cnt[g] = cnt.get(g, 0) + 1
        tables.append((L, tot, cnt))
    return tables


class Cache:
    """Absolute-discounting n-gram over the bytes of the current document seen so far."""
    def __init__(self, order):
        self.order, self.grams, self.ctxs = order, {}, {}

    def prob(self, hist, y):
        p, conf = 1.0 / 256, []
        for k in range(1, self.order + 1):
            if len(hist) < k - 1:
                conf.append(0.0)
                continue
            h = hist[len(hist) - (k - 1):]
            e = self.ctxs.get(h)
            if e is None:
                conf.append(0.0)
                continue
            total, distinct = e
            c = self.grams.get(h + bytes((y,)), 0)
            p = (max(c - CACHE_D, 0) + CACHE_D * distinct * p) / total
            conf.append(math.log1p(total) / 5)
        return p, conf

    def add(self, hist, y):
        for k in range(1, self.order + 1):
            if len(hist) < k - 1:
                break
            h = hist[len(hist) - (k - 1):]
            g = h + bytes((y,))
            new = g not in self.grams
            self.grams[g] = self.grams.get(g, 0) + 1
            t, u = self.ctxs.get(h, (0, 0))
            self.ctxs[h] = (t + 1, u + (1 if new else 0))


def features(model, tables, docs):
    """Per byte: component probabilities of the true byte (used only inside the loss) and
    answer-free confidence features for the gate."""
    N = model.order
    P, Fe, C, Y = [], [], [], []
    for doc in docs:
        hist = ngram.BOUNDARY * max(N - 1, CTX, max(MATCH_LENS))
        cache, own = Cache(CACHE_ORDER), b""
        for y in doc:
            # global Kneser-Ney, keeping the probability after each order
            p, ps, fs = 1.0 / 256, [1.0 / 256], []
            for k in range(1, N + 1):
                h = hist[len(hist) - (k - 1):]
                e = model.ctx[k].get(h)
                if e is None:
                    fs += [0.0, 0.0]
                else:
                    total, gamma = e
                    c = model.counts[k].get(h + bytes((y,)), 0)
                    p = ((c - model.discounts[k][min(c, 3) - 1]) if c else 0.0) / total + gamma * p
                    fs += [math.log1p(total) / 10, gamma]
                ps.append(p)
            p_global = p
            # cache over this document
            p_cache, cconf = cache.prob(own, y)
            # long matches, smoothed toward the global prediction
            p_match, mconf = [], []
            for L, tot, cnt in tables:
                ctx = hist[len(hist) - L:]
                t = tot.get(hash(ctx), 0)
                c = cnt.get(hash(ctx + bytes((y,))), 0) if t else 0
                p_match.append((c + 0.5 * p_global) / (t + 0.5))
                mconf.append(math.log1p(t) / 5)
            P.append(ps + [p_cache] + p_match)
            Fe.append(fs + cconf + mconf + [math.log1p(len(own)) / 8])
            C.append(list(hist[-CTX:]))
            Y.append(y)
            cache.add(own, y)
            own += bytes((y,))
            hist = hist[1:] + bytes((y,))
    return (torch.tensor(P, dtype=torch.float64), torch.tensor(Fe, dtype=torch.float32),
            torch.tensor(C, dtype=torch.long))


class Gate(nn.Module):
    def __init__(self, n_feats, n_comp, emb=6, hidden=48):
        super().__init__()
        self.emb = nn.Embedding(256, emb)
        self.hid = nn.Linear(CTX * emb + n_feats, hidden)
        self.out = nn.Linear(hidden, n_comp)

    def forward(self, ctx, feats, P, use):
        h = torch.tanh(self.hid(torch.cat([self.emb(ctx).flatten(1), feats], 1)))
        logits = self.out(h).masked_fill(~use, float("-inf"))
        w = F.softmax(logits, 1).double()
        return -torch.log2((w * P).sum(1))


def train_gate(tr, te, use, epochs, seed=0):
    torch.manual_seed(seed)
    gate = Gate(tr[1].shape[1], tr[0].shape[1])
    opt = torch.optim.Adam(gate.parameters(), lr=3e-3)
    n = len(tr[0])
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            loss = gate(tr[2][idx], tr[1][idx], tr[0][idx], use).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return gate(te[2], te[1], te[0], use).mean().item(), sum(p.numel() for p in gate.parameters())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="global n-gram from `ngram.py train`")
    ap.add_argument("--data", required=True, help="the .jsonl the global model was trained on")
    ap.add_argument("--counted-bytes", type=int, required=True, help="--max-bytes used to train --model")
    ap.add_argument("--gate-bytes", type=int, default=1_000_000)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    model = ngram.load(a.model)
    text, _ = ngram.build_stream([a.data], a.counted_bytes)
    log(f"global n-gram: order {model.order}, {len(text):,} bytes counted")
    tables = build_match_tables(text, MATCH_LENS)
    log(f"match tables for lengths {MATCH_LENS}: {sum(len(t[1]) for t in tables):,} contexts")
    del text

    gate_docs, seen, got = [], 0, 0
    for d in ngram.read_docs([a.data]):
        start, seen = seen, seen + len(d) + 1
        if start < a.counted_bytes:
            continue
        gate_docs.append(d); got += len(d)
        if got >= a.gate_bytes:
            break
    tr = features(model, tables, gate_docs)
    log(f"gate training features: {len(tr[0]):,} bytes from {len(gate_docs)} files the model never counted")
    te = features(model, tables, list(ngram.read_docs([a.heldout])))
    log(f"held-out features: {len(te[0]):,} bytes")

    N = model.order
    n_comp = tr[0].shape[1]           # orders 0..N, cache, matches
    idx_cache, idx_match = N + 1, list(range(N + 2, n_comp))
    base = (-torch.log2(te[0][:, N])).mean().item()

    def mask(cache, match):
        m = torch.zeros(n_comp, dtype=torch.bool)
        m[:N + 1] = True
        if cache:
            m[idx_cache] = True
        if match:
            m[idx_match] = True
        return m

    rows = [("global n-gram alone (Kneser-Ney)", base, 0)]
    for name, c, m in (("+ learned mixer over its orders", False, False),
                       ("+ file cache", True, False),
                       ("+ long matches", False, True),
                       ("Coda 0: all components", True, True)):
        bits, params = train_gate(tr, te, mask(c, m), a.epochs)
        rows.append((name, bits, params))
        log(f"{name}: {bits:.4f}")

    print(f"\nheld-out code ({len(te[0]):,} bytes, files cut to 1,500 characters), bits per byte:")
    for name, bits, params in rows:
        extra = f"  (gate {params:,} params)" if params else ""
        print(f"  {name:36s} {bits:.4f}  {(bits / base - 1) * 100:+5.1f}%{extra}")


if __name__ == "__main__":
    main()
