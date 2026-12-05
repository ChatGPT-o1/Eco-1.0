#!/usr/bin/env python3
"""Kinds of words, by counting, for typed template slots (chat/smarter_templates.py).

Words that are used in the same places are one kind ({weekday}, {feeling}, {city}...). Each word is described by the
words that appear 1 and 2 places to its left and right (and sentence starts and ends), counted over the corpus's
training text plus extra conversation text that no test uses; the counts are weighted (PPMI, with the usual smoothing
of context counts), reduced by SVD, and grouped by k-means. The most common words are left out of the grouping: they
stay literal in every template, so kinds are spent only on the words that become slots.

Quality check without labels: a class bigram model on held-out replies. For each slot word (not among the 100 most
common), P(its kind | the token before) x P(the word | its kind), with the token before taken as itself if common,
else its kind. Lower perplexity = the kinds hold words that really stand in for each other in the same places, and a
kind tells more about its word: what slot filling needs.

  python3 -I chat/word_kinds.py dailydialog chat_docs.txt soda_docs.txt
  python3 -I chat/word_kinds.py soda10k soda_docs.txt soda_docs.txt 10000
"""
import collections, math, os, re, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import WORD, SEED, load  # noqa: E402

LITERAL_MIN = 100  # the most common words, never slots, not grouped
EXTRA_FROM = 50_000_000  # extra text: SODA bytes past every test's sample (soda10k reads the first 40 MB)
EXTRA_BYTES = int(os.environ.get("EXTRA_MB", 150)) * 1_000_000
N_CTX = 2000
DIMS = 150


def toks(text):
    return WORD.findall(re.sub(r"\d+", "#", text.lower()))


def extra_convs(path, start=EXTRA_FROM, size=EXTRA_BYTES):
    """Conversations (lists of turns) from a slice of the file no test reads (soda10k reads its first 40 MB)."""
    with open(path, "rb") as f:
        f.seek(start)
        raw = f.read(size).decode("utf-8", errors="ignore")
    docs = raw.split("\x00")[1:-1]  # drop the partial first and last conversations
    return [t for t in ([l.split(": ", 1)[1].strip() for l in d.split("\n") if ": " in l] for d in docs) if len(t) >= 2]


def extra_text(path, start=EXTRA_FROM, size=EXTRA_BYTES):
    return [t for c in extra_convs(path, start, size) for t in c]


def old_kinds(texts, n_kinds):
    """The first version: immediate neighbours, plain PPMI, SVD, k-means over every word seen 3+ times."""
    cnt = collections.Counter(t for x in texts for t in toks(x))
    vocab = [w for w, c in cnt.most_common() if c >= 3]
    vid = {w: i for i, w in enumerate(vocab)}
    ctx = {w: i for i, w in enumerate(vocab[:1000])}
    M = np.zeros((len(vocab), 2000), np.float32)
    for x in texts:
        t = toks(x)
        for a, b in zip(t, t[1:]):
            if a in vid and b in ctx: M[vid[a], 1000 + ctx[b]] += 1
            if b in vid and a in ctx: M[vid[b], ctx[a]] += 1
    tot = M.sum(); pw = M.sum(1, keepdims=True) / tot; pc = M.sum(0, keepdims=True) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.nan_to_num(np.maximum(np.log((M / tot) / (pw * pc)), 0))
    U, S, _ = np.linalg.svd(P, full_matrices=False)
    E = U[:, :100] * S[:100]
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    rng = np.random.default_rng(SEED)
    C = E[rng.choice(len(E), n_kinds, replace=False)]
    for _ in range(25):
        a = (E @ C.T).argmax(1)
        for k in range(n_kinds):
            if (a == k).any():
                C[k] = E[a == k].mean(0); C[k] /= np.linalg.norm(C[k]) + 1e-9
    return {w: int(k) for w, k in zip(vocab, a)}, vocab


def context_counts(vocab, texts, n_ctx=N_CTX):
    """Rows: vocab words. Columns: 4 positions (2 left, 1 left, 1 right, 2 right) x (n_ctx most common words + edge)."""
    vid = {w: i for i, w in enumerate(vocab)}
    V, W = len(vocab), n_ctx + 1
    ctx_of = np.full(V + 1, -1, np.int64); ctx_of[:min(n_ctx, V)] = np.arange(min(n_ctx, V)); ctx_of[V] = n_ctx  # V = edge
    M = np.zeros(V * 4 * W, np.float64)
    for b in range(0, len(texts), 200_000):
        ids = []
        for x in texts[b:b + 200_000]:
            ids += [V, V] + [vid.get(t, -1) for t in toks(x)]
        ids += [V, V]
        arr = np.array(ids, np.int64)
        for d, (left_pos, right_pos) in ((1, (1, 2)), (2, (0, 3))):
            a, c = arr[:-d], arr[d:]
            # a's right-d context is c; c's left-d context is a
            for row, other, pos in ((a, c, right_pos), (c, a, left_pos)):
                ok = (row >= 0) & (row < V) & (other >= 0)
                col = ctx_of[other[ok]]
                ok2 = col >= 0
                idx = row[ok][ok2] * 4 * W + pos * W + col[ok2]
                M += np.bincount(idx, minlength=V * 4 * W)
    return M.reshape(V, 4 * W).astype(np.float32)


def new_kinds(train_texts, extra_texts, n_kinds, alpha=0.75, power=0.5, min_total=5):
    """Words of the corpus's training text seen min_total+ times in it and the extra text together, ranked by how
    common they are in the corpus; their kinds from positional contexts over both texts."""
    cnt = collections.Counter(t for x in train_texts for t in toks(x))
    ext = collections.Counter(t for x in extra_texts for t in toks(x)) if extra_texts else collections.Counter()
    vocab = sorted((w for w in cnt if cnt[w] + ext[w] >= min_total), key=lambda w: (-cnt[w], -ext[w], w))
    M = context_counts(vocab, list(train_texts) + list(extra_texts))
    M = torch.from_numpy(M)
    tot = M.sum()
    pw = M.sum(1, keepdim=True) / tot
    cc = M.sum(0, keepdim=True) ** alpha; pc = cc / cc.sum()
    P = torch.clamp(torch.log((M / tot) / (pw * pc).clamp_min(1e-30)).nan_to_num(0, 0, 0), min=0)
    P[M == 0] = 0
    torch.manual_seed(SEED)
    U, S, _ = torch.svd_lowrank(P, q=DIMS + 20, niter=6)
    E = U[:, :DIMS] * S[:DIMS] ** power
    E = E / (E.norm(dim=1, keepdim=True) + 1e-9)
    # k-means (cosine) over the words that can become slots, k-means++ start; every word then joins its nearest kind
    X = E[LITERAL_MIN:]
    g = torch.Generator().manual_seed(SEED)
    C = [X[torch.randint(len(X), (1,), generator=g)].squeeze(0)]
    d2 = 2 - 2 * (X @ C[0])
    for _ in range(n_kinds - 1):
        i = torch.multinomial(d2.clamp_min(0) + 1e-12, 1, generator=g)
        C.append(X[i].squeeze(0)); d2 = torch.minimum(d2, 2 - 2 * (X @ C[-1]))
    C = torch.stack(C)
    for _ in range(40):
        a = (X @ C.T).argmax(1)
        C = torch.zeros_like(C).index_add_(0, a, X)
        empty = C.norm(dim=1) == 0
        C[empty] = X[torch.randint(len(X), (int(empty.sum()),), generator=g)]
        C = C / C.norm(dim=1, keepdim=True)
    a = (E @ C.T).argmax(1)
    return {w: int(k) for w, k in zip(vocab, a.tolist())}, vocab


def class_bigram_ppl(kind, vocab, train_texts, test_texts, words=None):
    """Perplexity of a class bigram model over slot words of the test text (rank >= LITERAL_MIN, with a kind, and in
    `words` if given)."""
    rank = {w: i for i, w in enumerate(vocab)}
    def cls(t):
        r = rank.get(t)
        if r is not None and r < LITERAL_MIN:
            return t
        return ("k", kind[t]) if t in kind else None
    big, uni, prev_n, wc, kc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    for x in train_texts:
        prev = "<s>"
        for t in toks(x):
            c = cls(t)
            if c is not None and isinstance(c, tuple):
                big[prev, c] += 1; prev_n[prev] += 1; uni[c] += 1; wc[t] += 1; kc[c] += 1
            prev = c
    n_uni = sum(uni.values())
    lp, n = 0.0, 0
    for x in test_texts:
        prev = "<s>"
        for t in toks(x):
            c = cls(t)
            if isinstance(c, tuple) and wc[t] and (words is None or t in words):
                p_c = 0.9 * (big[prev, c] / prev_n[prev] if prev_n[prev] else 0) + 0.1 * uni[c] / n_uni if prev is not None else uni[c] / n_uni
                lp += math.log(max(p_c, 1e-12)) + math.log(wc[t] / kc[c]); n += 1
            prev = c
    return math.exp(-lp / n), n


def show(kind, vocab, probe=("paris", "monday", "pizza", "doctor", "happy", "sister", "car", "dollars", "blue")):
    rank = {w: i for i, w in enumerate(vocab)}
    by = collections.defaultdict(list)
    for w, k in kind.items():
        if rank[w] >= LITERAL_MIN:
            by[k].append(w)
    for w in probe:
        if w in kind:
            print(f"      kind of {w!r:9s} ({len(by[kind[w]]):,} words): " + ", ".join(sorted(by[kind[w]], key=lambda x: rank[x])[:14]))


def main():
    name, path, extra_path = sys.argv[1:4]
    max_docs = int(sys.argv[4]) if len(sys.argv) > 4 else None
    n_kinds = int(os.environ.get("KINDS", 200))
    t0 = time.time()
    convs = load(path, max_docs)
    held = set(np.random.default_rng(SEED).permutation(len(convs))[: len(convs) // 10])
    train = [t for i, c in enumerate(convs) if i not in held for t in c]
    test = [t for i, c in enumerate(convs) if i in held for t in c[1:]]
    extra = extra_text(extra_path)
    print(f"{name}: {len(train):,} training turns; extra text {len(extra):,} turns ({sum(len(toks(x)) for x in extra[:20000]) / 20000:.1f} words each)", flush=True)
    variants = [("old: neighbours, corpus only", lambda: old_kinds(train, n_kinds))]
    variants += [("new contexts, corpus only", lambda: new_kinds(train, [], n_kinds)),
                 ("new contexts + extra text", lambda: new_kinds(train, extra, n_kinds))]
    results = {}
    for label, make in variants:
        kind, vocab = make()
        results[label] = (kind, vocab)
    common = set.intersection(*[set(k) for k, _ in results.values()])
    print(f"\n  {name}: {n_kinds} kinds; class bigram perplexity of held-out slot words (lower = better kinds)")
    print(f"    {'':34s} {'words with a kind':>18s} {'held-out slot words with a kind':>32s} {'ppl (shared words)':>19s}")
    for label, (kind, vocab) in results.items():
        ppl_all, n_all = class_bigram_ppl(kind, vocab, train, test)
        ppl, n = class_bigram_ppl(kind, vocab, train, test, common)
        top = set(vocab[:LITERAL_MIN])
        tot = sum(1 for x in test for t in toks(x) if t not in top)
        print(f"    {label:34s} {len(kind):18,} {n_all / tot:32.1%} {ppl:19,.0f}   ({time.time() - t0:.0f}s)", flush=True)
        show(kind, vocab)


if __name__ == "__main__":
    main()
