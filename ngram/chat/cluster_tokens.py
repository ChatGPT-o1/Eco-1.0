#!/usr/bin/env python3
"""Group Coda 0 Chat's 4096 tokens into 128 word classes by how they are used, and add them to tokens.json.

Each token is described by which frequent tokens appear just before and just after it (counts, square-rooted and
normalised); k-means then groups tokens used alike (verbs after "I", places, question words, punctuation...).
This is a fast stand-in for Brown clustering. A class n-gram can look further back than the token model.
  python3 -I chat/cluster_tokens.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K, CTXV, ITERS = 128, 400, 30
tok = json.load(open(os.path.join(HERE, "tokens.json")))
ids = np.fromfile(os.path.join(HERE, "tokens.bin"), dtype="<u2").astype(np.int64)
V = len(tok["vocab"])
freq = np.bincount(ids, minlength=V)
top = np.argsort(-freq)[:CTXV]
col = np.full(V, -1); col[top] = np.arange(CTXV)
X = np.zeros((V, 2 * CTXV))
prev, nxt = ids[:-1], ids[1:]
m = col[prev] >= 0; np.add.at(X, (nxt[m], col[prev[m]]), 1)            # left neighbours
m = col[nxt] >= 0; np.add.at(X, (prev[m], CTXV + col[nxt[m]]), 1)      # right neighbours
X = np.sqrt(X); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
rng = np.random.default_rng(0)
seen = np.where(freq > 0)[0]
C = X[rng.choice(seen[np.argsort(-freq[seen])][:2000], K, replace=False)]
for _ in range(ITERS):
    a = np.argmax(X @ C.T, 1)
    for k in range(K):
        mem = X[a == k]
        if len(mem): C[k] = mem.mean(0) / (np.linalg.norm(mem.mean(0)) + 1e-9)
a = np.argmax(X @ C.T, 1)
a[0] = 0  # <doc>
tok["classes"] = a.tolist()
json.dump(tok, open(os.path.join(HERE, "tokens.json"), "w"), separators=(",", ":"))
for k in np.argsort(-np.bincount(a, weights=freq, minlength=K))[:12]:
    mem = np.where(a == k)[0]
    print(k, [tok["vocab"][i] for i in mem[np.argsort(-freq[mem])][:10]])
