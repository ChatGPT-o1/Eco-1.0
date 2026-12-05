#!/usr/bin/env python3
"""How far do templates scale? The cafe method (group replies that share most of their words, rarity weighted; a
chooser picks a group from the message) applied to open conversation, at growing numbers of templates and chooser sizes.

For each corpus:
  1. Templates: the training replies are grouped exactly as in chat/cafe/train_cafe.py (cosine >= SIM of rarity-weighted
     word counts, most frequent first), using 512-number random projections of the word vectors so that 100K+ replies can
     be grouped. Coverage(T): the share of held-out replies whose nearest group is among the T largest.
  2. Choosers: bag of message words -> tanh hidden layer -> T templates, at several sizes, trained on the training pairs
     whose reply falls in the top T, scored on the held-out pairs.
  3. End to end: coverage(T) x accuracy = the share of all held-out turns where the template system says the same kind
     of thing the real speaker said. For comparison, Coda 0 Cafe: 93% coverage x 81% = 75%.

  python3 -I chat/scale_templates.py dailydialog chat_docs.txt [soda soda_docs.txt 20000]
"""
import collections, re, sys, time
import numpy as np
import torch

SIM, DIM, SEED = 0.5, 512, 0
WORD = re.compile(r"[a-z']+|#")
T_GRID = (30, 100, 300, 1000, 3000, 10000)
CHOOSER_T = (30, 300, 3000)
CHOOSERS = ((300, 8), (300, 64), (3000, 64), (3000, 512))  # (input words, hidden units)
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)


def load(path, max_docs=None):
    """Conversations as lists of turns (\\x00 between conversations, "Speaker: text" lines), sampled if max_docs."""
    if max_docs:
        raw = open(path, encoding="utf-8").read(max_docs * 4000)  # enough text for a random sample of max_docs
        docs = raw.split("\x00")[:-1]
        rng = np.random.default_rng(SEED)
        docs = [docs[i] for i in rng.permutation(len(docs))[:max_docs]]
    else:
        docs = open(path, encoding="utf-8").read().split("\x00")
    return [t for t in ([l.split(": ", 1)[1].strip() for l in d.split("\n") if ": " in l] for d in docs) if len(t) >= 2]


def key(r):
    return " ".join(WORD.findall(re.sub(r"\d+", "#", r.lower())))


class Grouper:
    def __init__(self, keys):  # keys: Counter of training reply forms
        df = collections.Counter(w for k in keys for w in set(k.split()))
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        self.idf = np.array([np.log(len(keys) / df[w]) + 1 for w in sorted(df)], np.float32)
        self.R = np.random.default_rng(SEED).standard_normal((len(self.vocab), DIM)).astype(np.float32) / np.sqrt(DIM)

    def project(self, ks):
        out = np.zeros((len(ks), DIM), np.float32)
        for i, k in enumerate(ks):
            c = collections.Counter(self.vocab[w] for w in k.split() if w in self.vocab)
            if c:
                ids = np.fromiter(c.keys(), int); wt = np.fromiter(c.values(), np.float32) * self.idf[ids]
                out[i] = (wt / np.linalg.norm(wt)) @ self.R[ids]
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n > 0, n, 1)

    def cluster(self, keys, batch=2048):
        """Leader clustering, most frequent form first; in batches against existing leaders, then in order inside."""
        forms = [k for k, _ in keys.most_common()]
        P = self.project(forms)
        L = np.zeros((len(forms), DIM), np.float32); nl = 0
        assign = np.full(len(forms), -1)
        for b in range(0, len(forms), batch):
            X = P[b:b + batch]
            if nl:
                S = X @ L[:nl].T
                j = S.argmax(1); ok = S[np.arange(len(X)), j] >= SIM
                assign[b:b + batch][ok] = j[ok]
            rest = np.where(assign[b:b + batch] < 0)[0]
            if len(rest):
                Sr = X[rest] @ X[rest].T
                new = []  # positions in rest that became leaders
                for p in range(len(rest)):
                    if new:
                        s = Sr[p, new]; q = int(s.argmax())
                        if s[q] >= SIM:
                            assign[b + rest[p]] = assign[b + rest[new[q]]]; continue
                    L[nl] = X[rest[p]]; assign[b + rest[p]] = nl; nl += 1; new.append(p)
        self.L = L[:nl]
        size = np.zeros(nl)
        for f, a in zip(forms, assign):
            size[a] += keys[f]
        rank = np.empty(nl, int); rank[np.argsort(-size, kind="stable")] = np.arange(nl)
        self.form_rank = {f: int(rank[a]) for f, a in zip(forms, assign)}
        self.rank, self.size = rank, np.sort(size)[::-1]
        self.example = {}
        for f in forms:  # most frequent form of each group, by rank
            self.example.setdefault(self.form_rank[f], f)
        return nl

    def ranks(self, replies):
        """Template rank of each reply (its nearest group), or -1 if no group is similar enough."""
        ks = [key(r) for r in replies]
        out = np.array([self.form_rank.get(k, -1) for k in ks])
        todo = np.where(out < 0)[0]
        for b in range(0, len(todo), 4096):
            idx = todo[b:b + 4096]
            S = self.project([ks[i] for i in idx]) @ self.L.T
            j = S.argmax(1); ok = S[np.arange(len(idx)), j] >= SIM
            out[idx[ok]] = self.rank[j[ok]]
        return out


def train_chooser(msgs, y, msgs_t, yt, T, V, H, vocab_rank, epochs=8):
    torch.manual_seed(SEED)
    words = {w: i for i, w in enumerate(vocab_rank[:V])}
    def bags(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += sorted({words[w] for w in WORD.findall(m.lower()) if w in words}) or [V]
        return torch.tensor(idx), torch.tensor(off)
    emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)  # word V: a message with no known word
    b1, out = torch.nn.Parameter(torch.zeros(H)), torch.nn.Linear(H, T)
    params = list(emb.parameters()) + [b1] + list(out.parameters())
    n_par = V * H + H + H * T + T
    opt = torch.optim.Adam(params, lr=3e-3)
    yt_ = torch.tensor(y)
    for _ in range(epochs):
        perm = np.random.default_rng(_).permutation(len(msgs))
        for b in range(0, len(perm), 512):
            ids = perm[b:b + 512]
            i, o = bags([msgs[k] for k in ids])
            loss = torch.nn.functional.cross_entropy(out(torch.tanh(emb(i, o) + b1)), yt_[ids])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        i, o = bags(msgs_t)
        pred = out(torch.tanh(emb(i, o) + b1)).argmax(1).numpy()
    return n_par, float((pred == yt).mean())


def run(name, convs):
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    tr = [(c[k], c[k + 1]) for i, c in enumerate(convs) if i not in held for k in range(len(c) - 1)]
    te = [(c[k], c[k + 1]) for i, c in enumerate(convs) if i in held for k in range(len(c) - 1)]
    keys = collections.Counter(key(r) for _, r in tr)
    log(f"{name}: {len(convs):,} conversations, {len(tr):,} training pairs, {len(te):,} held-out pairs; "
        f"{len(keys):,} different reply forms ({sum(1 for v in keys.values() if v == 1) / len(keys):.0%} occur once)")
    g = Grouper(keys)
    n = g.cluster(keys)
    log(f"{name}: {n:,} groups of replies (templates) found; largest 12:")
    for r in range(12):
        print(f"      {int(g.size[r]):6,}  {g.example[r]}")
    rt = g.ranks([r for _, r in te])
    print(f"\n  {name}: share of held-out replies a template covers, by number of templates")
    cov = {}
    for T in T_GRID + (n,):
        cov[T] = float(((rt >= 0) & (rt < T)).mean())
        print(f"    {T:>9,} templates: {cov[T]:6.1%}" + ("   (every group found)" if T == n else ""))
    # repeated messages: how often do they get their most common template? (the ceiling for any chooser)
    rtr = g.ranks([r for _, r in tr])
    vocab_rank = [w for w, _ in collections.Counter(w for m, _ in tr for w in set(WORD.findall(m.lower()))).most_common()]
    print(f"\n  {name}: choosers (message words -> hidden -> template); end to end = coverage x accuracy")
    rows = []
    for T in CHOOSER_T:
        m_tr = [(m, int(y)) for (m, _), y in zip(tr, rtr) if 0 <= y < T]
        m_te = [(m, int(y)) for (m, _), y in zip(te, rt) if 0 <= y < T]
        rep = collections.defaultdict(collections.Counter)
        for m, y in m_tr:
            rep[" ".join(sorted(set(WORD.findall(m.lower()))))][y] += 1
        multi = [c for c in rep.values() if sum(c.values()) > 1]
        ceil = sum(c.most_common(1)[0][1] for c in multi) / max(1, sum(sum(c.values()) for c in multi))
        maj = np.bincount([y for _, y in m_tr], minlength=T).argmax()
        base = np.mean([y == maj for _, y in m_te])
        print(f"    top {T:,} templates: {len(m_tr):,} training pairs, coverage {cov[T]:.1%}; always the most common: "
              f"{base:.1%}; a repeated message gets its usual template {ceil:.0%} of the time")
        for V, H in CHOOSERS:
            n_par, acc = train_chooser([m for m, _ in m_tr], np.array([y for _, y in m_tr]), [m for m, _ in m_te],
                                       np.array([y for _, y in m_te]), T, V, H, vocab_rank)
            rows.append((T, n_par, acc, cov[T] * acc))
            print(f"      {n_par:>10,} params ({V:,} words, {H} hidden): accuracy {acc:5.1%}   end to end {cov[T] * acc:5.1%}", flush=True)
    return rows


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
