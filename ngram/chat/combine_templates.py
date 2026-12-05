#!/usr/bin/env python3
"""Combinations of templates: build a reply from parts (sentences) instead of picking a whole reply.

Same corpora, split and grouping as chat/scale_templates.py, but the units are sentences:
  1. Parts: every training reply is split into sentences; sentences that share most of their words (rarity weighted)
     form one part. A held-out reply can be built from the top T parts if each of its sentences belongs to one of them.
     Compared with whole-reply templates at the same T on the same split.
  2. Combiner: the message's words -> tanh hidden layer; then up to 3 slots, each picking a part or "stop" from the
     hidden layer plus the part picked before it (so parts can be chosen to fit together). Scored on held-out replies
     that can be built: right only if the whole sequence of parts matches the real reply's.
  3. End to end = buildable share x sequence accuracy, comparable with whole templates' coverage x accuracy.

  python3 -I chat/combine_templates.py dailydialog chat_docs.txt [soda10k soda_docs.txt 10000]
"""
import collections, os, re, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import Grouper, load, key, WORD, SEED, log

T_GRID = (30, 100, 300, 1000, 3000, 10000)
COMBINER_T = (300, 3000)
COMBINERS = ((3000, 64), (3000, 512))  # (input words, hidden units)
SLOTS = 3
SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(reply):
    return [s for s in SPLIT.split(reply.strip()) if WORD.search(s.lower())]


class Combiner(torch.nn.Module):
    def __init__(self, V, H, T):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.b1 = torch.nn.Parameter(torch.zeros(H))
        self.prev = torch.nn.Embedding(T + 2, H)  # the part chosen before (T: unused, T+1: start)
        self.out = torch.nn.Linear(H, T + 1)  # T parts + stop
        self.n_par = (V + 1) * H + H + (T + 2) * H + H * (T + 1) + T + 1

    def forward(self, idx, off, prev):
        h = torch.tanh(self.emb(idx, off) + self.b1)
        return self.out(torch.tanh(h[:, None, :] + self.prev(prev)))


def run(name, convs):
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    tr = [(c[k], c[k + 1]) for i, c in enumerate(convs) if i not in held for k in range(len(c) - 1)]
    te = [(c[k], c[k + 1]) for i, c in enumerate(convs) if i in held for k in range(len(c) - 1)]

    # whole-reply templates on this split, for comparison
    wkeys = collections.Counter(key(r) for _, r in tr)
    gw = Grouper(wkeys); gw.cluster(wkeys)
    rw = gw.ranks([r for _, r in te])

    # parts: sentences
    tr_s = [sentences(r) for _, r in tr]
    te_s = [sentences(r) for _, r in te]
    skeys = collections.Counter(key(s) for ss in tr_s for s in ss)
    original = {}
    for ss in tr_s:
        for s in ss:
            original.setdefault(key(s), s)
    n_sent = np.mean([len(ss) for ss in tr_s])
    log(f"{name}: {len(tr):,} training replies, {n_sent:.1f} sentences each on average; {len(skeys):,} different sentence "
        f"forms ({sum(1 for v in skeys.values() if v == 1) / len(skeys):.0%} occur once)")
    gp = Grouper(skeys); n = gp.cluster(skeys)
    log(f"{name}: {n:,} parts found; largest 15:")
    for r in range(15):
        print(f"      {int(gp.size[r]):6,}  {original[gp.example[r]]}")

    def part_ranks(groups):
        flat = [s for ss in groups for s in ss]
        rk = gp.ranks(flat) if flat else np.array([])
        out, i = [], 0
        for ss in groups:
            out.append(rk[i:i + len(ss)]); i += len(ss)
        return out
    pr_te = part_ranks(te_s)
    worst = np.array([(r.max() if len(r) and (r >= 0).all() else 10 ** 9) for r in pr_te])  # every sentence must be a part
    slots = np.array([len(r) for r in pr_te])
    sent_rk = np.concatenate([r for r in pr_te if len(r)])
    print(f"\n  {name}: share of held-out replies that can be produced, by size of the inventory")
    print(f"    {'':>10s}  {'whole templates':>16s}  {'parts, any number':>18s}  {'parts, at most 3':>17s}  {'sentences covered':>18s}")
    cov = {}
    for T in T_GRID:
        whole = ((rw >= 0) & (rw < T)).mean()
        anyn = (worst < T).mean()
        cov[T] = ((worst < T) & (slots <= SLOTS)).mean()
        sent = ((sent_rk >= 0) & (sent_rk < T)).mean()
        print(f"    {T:>10,}  {whole:16.1%}  {anyn:18.1%}  {cov[T]:17.1%}  {sent:18.1%}")

    pr_tr = part_ranks(tr_s)
    vocab_rank = [w for w, _ in collections.Counter(w for m, _ in tr for w in set(WORD.findall(m.lower()))).most_common()]
    print(f"\n  {name}: combiner (message -> up to {SLOTS} parts, each seeing the part before); end to end = buildable x accuracy")
    for T in COMBINER_T:
        def seqs(prs, pairs):
            return [(m, [int(x) for x in r], rp) for (m, rp), r in zip(pairs, prs) if 0 < len(r) <= SLOTS and (r >= 0).all() and r.max() < T]
        d_tr, d_te = seqs(pr_tr, tr), seqs(pr_te, te)
        for V, H in COMBINERS:
            n_par, acc, first, samples = train_combiner(d_tr, d_te, T, V, H, vocab_rank)
            print(f"    top {T:,} parts, {n_par:>10,} params ({V:,} words, {H} hidden): whole sequence right {acc:5.1%}, "
                  f"first part right {first:5.1%}   end to end {cov[T] * acc:5.1%}", flush=True)
        print(f"      examples (top {T:,} parts, largest combiner): message -> built reply   [real reply]")
        for m, built, real in samples:
            print(f"        {m[:60]!r} -> {' '.join(original[gp.example[p]] for p in built)!r}   [{real[:70]!r}]")


def train_combiner(d_tr, d_te, T, V, H, vocab_rank, epochs=8):
    torch.manual_seed(SEED)
    words = {w: i for i, w in enumerate(vocab_rank[:V])}
    def bags(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += sorted({words[w] for w in WORD.findall(m.lower()) if w in words}) or [V]
        return torch.tensor(idx), torch.tensor(off)
    def targets(batch):  # prev: start, p1, p2, p3 ; target: p1, p2, p3, stop (padded with -100)
        prev = torch.full((len(batch), SLOTS + 1), T + 1); tgt = torch.full((len(batch), SLOTS + 1), -100)
        for b, (_, s, _) in enumerate(batch):
            seq = s + [T]
            for k, p in enumerate(seq):
                tgt[b, k] = p
                if k + 1 <= SLOTS and k < len(s):
                    prev[b, k + 1] = p
        return prev, tgt
    model = Combiner(V, H, T)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for ep in range(epochs):
        perm = np.random.default_rng(ep).permutation(len(d_tr))
        for b in range(0, len(perm), 512):
            batch = [d_tr[k] for k in perm[b:b + 512]]
            i, o = bags([m for m, _, _ in batch]); prev, tgt = targets(batch)
            z = model(i, o, prev)
            loss = torch.nn.functional.cross_entropy(z.reshape(-1, T + 1), tgt.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
    # greedy building: up to 3 parts, never the same part twice, stop when "stop" wins
    with torch.no_grad():
        i, o = bags([m for m, _, _ in d_te])
        h = torch.tanh(model.emb(i, o) + model.b1)
        built = [[] for _ in d_te]; prev = torch.full((len(d_te),), T + 1); alive = torch.ones(len(d_te), dtype=torch.bool)
        for k in range(SLOTS):
            z = model.out(torch.tanh(h + model.prev(prev)))
            if k == 0:
                z[:, T] = -1e9  # the first slot must be a part
            for b in range(len(d_te)):
                for p in built[b]:
                    z[b, p] = -1e9
            pick = z.argmax(1)
            for b in range(len(d_te)):
                if alive[b]:
                    if pick[b] == T:
                        alive[b] = False
                    else:
                        built[b].append(int(pick[b]))
            prev = torch.where(pick == T, torch.full_like(pick, T + 1), pick)
    acc = float(np.mean([b == s for b, (_, s, _) in zip(built, d_te)]))
    first = float(np.mean([b[:1] == s[:1] for b, (_, s, _) in zip(built, d_te)]))
    rng = np.random.default_rng(1)
    pick = rng.permutation(len(d_te))[:10]
    samples = [(d_te[j][0], built[j], d_te[j][2]) for j in pick]
    return model.n_par, acc, first, samples


def main():
    torch.set_num_threads(4)
    a = sys.argv[1:]
    while a:
        name, path = a[0], a[1]
        max_docs = int(a[2]) if len(a) > 2 and a[2].isdigit() else None
        a = a[3:] if max_docs else a[2:]
        run(name, load(path, max_docs))
        print()


if __name__ == "__main__":
    main()
