#!/usr/bin/env python3
"""Train a ~1K-parameter looped transformer ALONE (no n-gram at inference), three ways:

  a) plain                 cross-entropy on the true next byte, random initialisation
  b) n-gram init           output bias from byte frequencies, embeddings from an SVD of the n-gram's bigram table
  c) n-gram init + distil  as b, and the loss also matches the n-gram's full next-byte distribution

The question: does the n-gram make the network train faster? Held-out bits/byte is measured at several points
during training. A live ETA line shows progress for each stage and the whole run.

  python -I netonly.py --model runs/code6.pkl --data msdata/count_code.jsonl --skip-bytes 8000000 \
      --heldout msdata/heldout_code.jsonl
"""
import argparse, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram

CTX = 16


class ETA:
    """Progress line with a smoothed time per step and the time left for this stage and the whole run."""
    def __init__(self, run_total_steps):
        self.run_total, self.run_done, self.t_start = run_total_steps, 0, time.time()

    def stage(self, name, total):
        self.name, self.total, self.done, self.rate, self.t0, self.last = name, total, 0, None, time.time(), 0.0
        self.last_t, self.last_done = self.t0, 0

    def pause(self, seconds):
        """Exclude time spent outside the stage's own work (e.g. evaluation) from its rate."""
        self.t0 += seconds
        self.last_t += seconds

    def step(self, n=1):
        self.done += n
        self.run_done += n
        now = time.time()
        if now - self.last < 2 and self.done < self.total:
            return
        # rate from the steps since the last update, so one-off costs (compiling, first batches) fade out
        if self.rate is None:
            per = (now - self.t0) / self.done
        else:
            per = (now - self.last_t) / max(1, self.done - self.last_done)
        self.rate = per if self.rate is None else 0.5 * self.rate + 0.5 * per
        self.last_t, self.last_done = now, self.done
        left = self.rate * (self.total - self.done)
        run_left = self.rate * (self.run_total - self.run_done)
        print(f"\r  {self.name}: {self.done / self.total:6.1%}  {self.rate * 1000:6.2f} ms/step  "
              f"ETA {fmt(left)}  (whole run {fmt(run_left)})   ", end="", flush=True)
        self.last = now
        if self.done >= self.total:
            print(f"\n  {self.name}: done in {fmt(now - self.t0)}", flush=True)


def fmt(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def followers(model):
    """Per order: context -> (next bytes, discounted probability mass, gamma). Lets numpy build each
    full Kneser-Ney distribution from a few vector operations instead of 256 lookups per order."""
    out = [None]
    for k in range(1, model.order + 1):
        acc = {}
        for gram, c in model.counts[k].items():
            acc.setdefault(gram[:-1], ([], []))
            acc[gram[:-1]][0].append(gram[-1])
            acc[gram[:-1]][1].append(c - model.discounts[k][min(c, 3) - 1])
        fol = {}
        for h, (bs, vs) in acc.items():
            total, gamma = model.ctx[k][h]
            fol[h] = (np.array(bs), np.array(vs) / total, gamma)
        out.append(fol)
    return out


def teacher(fol, order, hist):
    P = np.full(256, 1 / 256)
    for k in range(1, order + 1):
        e = fol[k].get(hist[len(hist) - (k - 1):])
        if e is not None:
            P *= e[2]
            P[e[0]] += e[1]
    return P


def windows(docs):
    """Last-CTX-byte contexts and targets for every byte of every document (NUL-padded at the start)."""
    X, Y = [], []
    for d in docs:
        a = np.frombuffer(b"\x00" * CTX + d, dtype=np.uint8)
        idx = np.arange(len(d))[:, None] + np.arange(CTX)[None, :]
        X.append(a[idx]); Y.append(a[CTX:])
    return torch.from_numpy(np.concatenate(X).astype(np.int64)), torch.from_numpy(np.concatenate(Y).astype(np.int64))


class LoopedLM(nn.Module):
    def __init__(self, loops=4, d=8, e=2):
        super().__init__()
        self.loops = loops
        self.emb = nn.Embedding(256, e)
        self.up = nn.Linear(e, d, bias=False)
        self.pos = nn.Parameter(torch.zeros(CTX, d))
        self.ln1, self.ln2, self.lnf = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.down = nn.Linear(d, e, bias=False)
        self.bias = nn.Parameter(torch.zeros(256))
        self.register_buffer("mask", torch.full((CTX, CTX), float("-inf")).triu(1))

    def forward(self, x):
        x = self.up(self.emb(x)) + self.pos
        for _ in range(self.loops):  # one shared block, applied `loops` times
            q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
            x = x + self.o(((q @ k.transpose(1, 2)) / 8 ** 0.5 + self.mask).softmax(-1) @ v)
            x = x + self.mlp(self.ln2(x))
        return self.down(self.lnf(x[:, -1])) @ self.emb.weight.T + self.bias


def ngram_init(net, fol, order, byte_freq):
    """Output bias = log byte frequency; embeddings = top-2 SVD directions of log P(next | previous byte)."""
    with torch.no_grad():
        net.bias.copy_(torch.log(byte_freq))
        net.down.weight.zero_()  # start at exactly the byte frequencies; SVD embeddings shape learning from step 1
        M = np.log(np.stack([teacher(fol, min(order, 2), bytes([a])) for a in range(256)]))
        M -= M.mean(1, keepdims=True)
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        E = U[:, :2] * S[:2]
        net.emb.weight.copy_(torch.from_numpy(E / E.std(0, keepdims=True)).float())


def heldout_bits(net, X, Y, limit=None):
    X, Y = (X[:limit], Y[:limit]) if limit else (X, Y)
    with torch.no_grad():
        return torch.cat([F.cross_entropy(net(X[i:i + 8192]), Y[i:i + 8192], reduction="none")
                          for i in range(0, len(Y), 8192)]).mean().item() / math.log(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="n-gram teacher (from ngram.py train)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--skip-bytes", type=int, required=True, help="bytes the n-gram counted; skipped for training")
    ap.add_argument("--train-bytes", type=int, default=1_000_000)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--compile", choices=["auto", "on", "off"], default="auto",
                    help="torch.compile: ~1.5x faster steps on these CPUs but ~25 s to compile; auto = when it pays back")
    ap.add_argument("--eval-bytes", type=int, default=60_000, help="held-out slice scored at checkpoints")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the n-gram distribution in variant c")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())

    print("loading n-gram teacher", flush=True)
    model = ngram.load(a.model)
    docs, seen, got = [], 0, 0
    for d in ngram.read_docs([a.data]):
        start, seen = seen, seen + len(d) + 1
        if start < a.skip_bytes:
            continue
        docs.append(d); got += len(d)
        if got >= a.train_bytes:
            break
    X, Y = windows(docs)
    Xt, Yt = windows(list(ngram.read_docs([a.heldout])))
    n, steps_per_variant = len(Y), a.epochs * math.ceil(len(Y) / a.batch)
    eta = ETA(run_total_steps=n + 3 * steps_per_variant)

    print("indexing n-gram followers", flush=True)
    fol = followers(model)
    eta.stage("n-gram teacher distributions", n)
    soft = np.empty((n, 256), dtype=np.float32)
    i = 0
    for d in docs:
        hist = b"\x00" * (model.order - 1)
        for b in d:
            soft[i] = teacher(fol, model.order, hist)
            hist = hist[1:] + bytes((b,)) if model.order > 1 else b""
            i += 1
            if i % 2000 == 0 or i == n:
                eta.step(2000 if i % 2000 == 0 else i % 2000)
    soft = torch.from_numpy(soft)
    teacher_bits = (-torch.log2(soft[torch.arange(n), Y])).mean().item()
    byte_freq = (torch.bincount(Y, minlength=256).float() + 1) / (n + 256)
    print(f"  training bytes: {n:,}; n-gram's own bits/byte on them: {teacher_bits:.4f}", flush=True)

    checkpoints = {int(steps_per_variant * f) for f in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)}
    curves = {}
    for name in ("a plain", "b n-gram init", "c n-gram init + distil"):
        torch.manual_seed(0)
        net = LoopedLM(a.loops)
        if name[0] in "bc":
            ngram_init(net, fol, model.order, byte_freq)
        start_bits = heldout_bits(net, Xt, Yt, a.eval_bytes)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_per_variant, pct_start=0.05)
        fwd = net
        if a.compile == "on" or (a.compile == "auto" and steps_per_variant * a.batch > 1_500_000):
            fwd = torch.compile(net)
        curve, step = [(0, start_bits)], 0
        eta.stage(f"variant {name}", steps_per_variant)
        for ep in range(a.epochs):
            perm = torch.randperm(n)
            for j in range(0, n, a.batch):
                idx = perm[j:j + a.batch]
                logits = fwd(X[idx])
                loss = F.cross_entropy(logits, Y[idx])
                if name[0] == "c":
                    loss = (1 - a.alpha) * loss + a.alpha * -(soft[idx] * F.log_softmax(logits, 1)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                step += 1
                eta.step()
                if step in checkpoints:
                    te = time.time()
                    curve.append((step, heldout_bits(net, Xt, Yt, a.eval_bytes)))
                    eta.pause(time.time() - te)
        final = heldout_bits(net, Xt, Yt)
        curves[name] = (curve, final)
        print(f"  params {sum(p.numel() for p in net.parameters()):,}; full held-out {final:.4f}; "
              f"{a.eval_bytes // 1000} KB slice by step: "
              + ", ".join(f"{s}:{b:.3f}" for s, b in curve), flush=True)

    print(f"\nheld-out code, {len(Yt):,} bytes; network alone ({a.loops} loops), no n-gram at inference")
    target = curves["a plain"][0][-1][1]
    for name, (curve, final) in curves.items():
        reach = next((s for s, b in curve if b <= target), None)
        print(f"  {name:24s} start {curve[0][1]:.3f}  final {final:.4f}  "
              f"reaches plain's final (slice) score at step {reach if reach is not None else 'never'} of {steps_per_variant}")


if __name__ == "__main__":
    main()
