#!/usr/bin/env python3
"""Phrases: build replies from short pieces of real text, chained by a small model (between templates and writing).

1. Phrases by counting: every run of 1-6 tokens (words and . , ! ?) seen 3+ times in the training replies is a
   candidate; each training reply is split into the fewest pieces (copying a word from the conversation is a piece too,
   as copy slots were); phrases are ranked by how often those splits use them. The top N are the inventory.
2. Coverage: share of held-out replies that can be built from the top N phrases (+ copying), and pieces per reply.
3. Chainer: message words + the last two pieces -> the next piece (a phrase, copy, or stop); two tanh layers. Replies
   are decoded with a beam of 4.
4. End to end, the same held-out messages and the same test for every system: is the system's reply close to what the
   person really said (rarity-weighted cosine >= 0.5, as in chat/smarter_templates.py)? Systems: phrases (chainer),
   templates (whole replies with copy slots, chosen by a chooser), lookup (the reply to the most similar training
   message). Copy pieces and copy slots take the message's uncommon words, rarest first (never the real reply's).

  python3 -I chat/phrases.py dailydialog chat_docs.txt [soda10k soda_docs.txt 10000]
"""
import collections, math, os, re, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import Grouper, load, SEED, log  # noqa: E402
from smarter_templates import toks, pairs_of  # noqa: E402

PTOK = re.compile(r"[a-z']+|#|[.,!?]")
MAXLEN, MINC = 6, 3
SIZES = (1000, 10000)
MSG_V, H = 3000, 256
N_TEST = int(os.environ.get("N_TEST", 2000))
EPOCHS = int(os.environ.get("EPOCHS", 4))
THREADS = int(os.environ.get("THREADS", 4))
SIM = 0.5


def ptoks(text):
    return PTOK.findall(re.sub(r"\d+", "#", text.lower()))


def render(tokens):
    s = " ".join(tokens)
    s = re.sub(r" ([.,!?])", r"\1", s)
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)


def ngram_counts(replies):
    """Counts of runs of 1..MAXLEN tokens; a run of n is counted only if both its (n-1)-runs were seen MINC+ times."""
    cnt = collections.Counter(t for r in replies for t in r)
    out = {(t,): c for t, c in cnt.items()}
    prev = {k for k, c in out.items() if c >= MINC}
    for n in range(2, MAXLEN + 1):
        c = collections.Counter()
        for r in replies:
            for i in range(len(r) - n + 1):
                g = tuple(r[i:i + n])
                if g[:-1] in prev and g[1:] in prev:
                    c[g] += 1
        keep = {k: v for k, v in c.items() if v >= MINC}
        out.update(keep); prev = set(keep)
    return out


class Segmenter:
    def __init__(self, units, cost, common):
        self.units, self.cost, self.common = units, cost, common  # units: tuple -> id; cost: id -> tie-break cost

    def can_copy(self, t, have):
        return t in have and t not in self.common and len(t) > 1 and t[0].isalpha()

    def split(self, tokens, have, unk=False):
        """Fewest pieces: list of unit ids, COPY (-1) or UNK (-2, only with unk=True); None if impossible."""
        n = len(tokens); best = [math.inf] * (n + 1); back = [None] * (n + 1); best[0] = 0.0
        for i in range(n):
            if best[i] == math.inf:
                continue
            if self.can_copy(tokens[i], have) and best[i] + 1 < best[i + 1]:
                best[i + 1] = best[i] + 1; back[i + 1] = (i, -1)
            for L in range(1, min(MAXLEN, n - i) + 1):
                u = self.units.get(tuple(tokens[i:i + L]))
                if u is not None:
                    c = best[i] + 1 + self.cost[u]
                    if c < best[i + L]:
                        best[i + L] = c; back[i + L] = (i, u)
            if unk and best[i] + 1.5 < best[i + 1]:
                best[i + 1] = best[i] + 1.5; back[i + 1] = (i, -2)
        if best[n] == math.inf:
            return None
        out, j = [], n
        while j > 0:
            i, u = back[j]; out.append(u); j = i
        return out[::-1]


class Chain(torch.nn.Module):
    """Message words + the last two pieces -> next piece (N phrases, copy, stop)."""
    def __init__(self, V, N, H):
        super().__init__()
        self.msg = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.p1 = torch.nn.Embedding(N + 3, H); self.p2 = torch.nn.Embedding(N + 3, H)
        self.b = torch.nn.Parameter(torch.zeros(H))
        self.mid = torch.nn.Linear(H, H)
        self.out = torch.nn.Linear(H, N + 2)
        self.n_par = sum(p.numel() for p in self.parameters())

    def forward(self, idx, off, p1, p2):
        return self.out(torch.tanh(self.mid(torch.tanh(self.msg(idx, off) + self.p1(p1) + self.p2(p2) + self.b))))


class Chooser(torch.nn.Module):
    def __init__(self, V, H, T):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.b1 = torch.nn.Parameter(torch.zeros(H))
        self.out = torch.nn.Linear(H, T)
        self.n_par = sum(p.numel() for p in self.parameters())

    def forward(self, idx, off):
        return self.out(torch.tanh(self.emb(idx, off) + self.b1))


def run(name, convs):
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    tr = [(set(h), m, r) for h, m, r in pairs_of([c for i, c in enumerate(convs) if i not in held])]
    te_all = [(set(h), m, r) for h, m, r in pairs_of([c for i, c in enumerate(convs) if i in held])]
    te_all = [x for x in te_all if toks(x[2])]
    test = [te_all[i] for i in np.random.default_rng(1).permutation(len(te_all))[:N_TEST]]
    common = {w for w, _ in collections.Counter(w for _, _, r in tr for w in toks(r)).most_common(150)}
    rep_tr = [ptoks(r) for _, _, r in tr]
    log(f"{name}: {len(tr):,} training replies ({np.mean([len(r) for r in rep_tr]):.1f} tokens each), "
        f"{len(te_all):,} held out ({len(test):,} used for the end-to-end test)")

    # 1. phrases
    cand = ngram_counts(rep_tr)
    cid = {k: i for i, k in enumerate(cand)}
    seg = Segmenter(cid, [0.001 / (1 + math.log(c)) for c in cand.values()], common)
    usage = collections.Counter()
    for (have, _, _), r in zip(tr, rep_tr):
        for u in seg.split(r, have, unk=True):
            if u >= 0:
                usage[u] += 1
    keys = list(cand)
    ranked = [keys[u] for u, _ in usage.most_common()]
    multi = sum(1 for k in ranked[:10000] if len(k) > 1)
    log(f"{name}: {len(cand):,} candidate runs; {len(ranked):,} used in the splits; {multi:,} of the top 10,000 are multi-word")
    print("      top phrases of 2+ tokens: " + " | ".join(render(list(k)) for k in [k for k in ranked if len(k) > 1][:30]))

    msg_vocab = {w: i for i, w in enumerate(w for w, _ in collections.Counter(w for _, m, _ in tr for w in set(toks(m))).most_common(MSG_V))}
    def msg_ids(m):
        return sorted({msg_vocab[w] for w in toks(m) if w in msg_vocab}) or [MSG_V]
    def bags(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += msg_ids(m)
        return torch.tensor(idx), torch.tensor(off)

    # the closeness test
    df = collections.Counter(w for _, _, r in tr for w in set(toks(r)))
    idf = lambda w: math.log(len(tr) / df.get(w, 1)) + 1
    def close(a, b):
        ca, cb = collections.Counter(a), collections.Counter(b)
        dot = sum(ca[w] * cb[w] * idf(w) ** 2 for w in ca if w in cb)
        na = math.sqrt(sum((c * idf(w)) ** 2 for w, c in ca.items())); nb = math.sqrt(sum((c * idf(w)) ** 2 for w, c in cb.items()))
        return na > 0 and nb > 0 and dot / (na * nb) >= SIM
    def fill_copies(tokens, have, m, r):
        """COPY pieces take the message's uncommon words, rarest first (never the real reply's: that would leak it)."""
        pool = sorted({t for t in toks(m) if seg.can_copy(t, have)}, key=lambda t: (df.get(t, 0), t))
        out, k = [], 0
        for t in tokens:
            if t is None:
                if pool:
                    out.append(pool[min(k, len(pool) - 1)]); k += 1
            else:
                out.append(t)
        return out

    results, examples = {}, collections.defaultdict(list)
    def score(label, outputs):
        """outputs: token lists (None = COPY) for the test messages."""
        built = [fill_copies(o, h, m, r) for o, (h, m, r) in zip(outputs, test)]
        ok = [close([t for t in b if t not in ".,!?"], toks(r)) for b, (_, _, r) in zip(built, test)]
        txt = [render(b) for b in built]
        results[label] = (float(np.mean(ok)), len(set(txt)) / len(txt), float(np.mean([len(toks(t)) for t in txt])))
        for j in range(8):
            examples[j].append((label, txt[j]))
        log(f"{name}: {label:38s} close to the real reply {np.mean(ok):6.1%}   different replies {len(set(txt)) / len(txt):5.0%}   "
            f"words per reply {results[label][2]:.1f}")

    # 3. lookup: the reply to the most similar training message
    g_m = Grouper(collections.Counter(" ".join(toks(m)) for _, m, _ in tr))
    P_tr = g_m.project([" ".join(toks(m)) for _, m, _ in tr]); P_te = g_m.project([" ".join(toks(m)) for _, m, _ in test])
    nn_ = np.concatenate([(P_te[b:b + 500] @ P_tr.T).argmax(1) for b in range(0, len(P_te), 500)])
    score("lookup (most similar message's reply)", [ptoks(tr[i][2]) for i in nn_])

    print(f"\n  {name}: share of held-out replies that can be built (copying allowed), and pieces per reply")
    for N in SIZES:
        units = {k: i for i, k in enumerate(ranked[:N])}
        segN = Segmenter(units, [0.001 * i / N for i in range(N)], common)
        sp = [segN.split(ptoks(r), h) for h, _, r in te_all]
        built_ok = [s is not None for s in sp]
        pieces = [len(s) for s in sp if s is not None]
        n_words = [len(ptoks(r)) for (_, _, r), s in zip(te_all, sp) if s is not None]
        print(f"    top {N:>6,} phrases: {np.mean(built_ok):6.1%} of replies, {np.mean(pieces):4.1f} pieces each "
              f"({np.mean(n_words) / np.mean(pieces):.1f} tokens per piece)", flush=True)

    # templates for comparison: whole replies with copy slots (the best template kind), coverage and a chooser
    def tform(have, r):
        out = []
        for t in toks(r):
            if seg.can_copy(t, have):
                if not out or out[-1] != "xcopyx":
                    out.append("xcopyx")
            else:
                out.append(t)
        return " ".join(out)
    f_tr = [tform(h, r) for h, _, r in tr]
    gk = collections.Counter(f_tr); g = Grouper(gk); g.cluster(gk)
    y_tr = np.array([g.form_rank[f] for f in f_tr]); y_te_all = g.ranks([tform(h, r) for h, _, r in te_all])
    for T in SIZES:
        print(f"    top {T:>6,} templates: {((y_te_all >= 0) & (y_te_all < T)).mean():6.1%} of replies (as close as a group's members)")

    print()
    for T in SIZES:
        d = [(m, int(y)) for (_, m, _), y in zip(tr, y_tr) if y < T]
        torch.manual_seed(SEED)
        ch = Chooser(MSG_V, H, T); opt = torch.optim.Adam(ch.parameters(), lr=3e-3)
        for ep in range(6):
            perm = np.random.default_rng(ep).permutation(len(d))
            for b in range(0, len(perm), 512):
                bt = [d[k] for k in perm[b:b + 512]]
                i, o = bags([m for m, _ in bt])
                loss = torch.nn.functional.cross_entropy(ch(i, o), torch.tensor([y for _, y in bt]))
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            i, o = bags([m for _, m, _ in test]); pick = ch(i, o).argmax(1).tolist()
        score(f"templates, top {T:,} ({ch.n_par / 1e6:.1f}M params)",
              [[None if t == "xcopyx" else t for t in g.example[p].split()] for p in pick])

    # 2-3. the chainer
    for N in SIZES:
        units = {k: i for i, k in enumerate(ranked[:N])}
        segN = Segmenter(units, [0.001 * i / N for i in range(N)], common)
        COPY, STOP, START = N, N + 1, N + 2
        steps, p_ids = [], 0
        for p, ((have, m, r), rt) in enumerate(zip(tr, rep_tr)):
            s = segN.split(rt, have, unk=True)
            if not s or -2 in s:
                continue
            seq = [COPY if u == -1 else u for u in s] + [STOP]
            p1 = p2 = START
            for u in seq:
                steps.append((p, p1, p2, u)); p2, p1 = p1, u
        steps = np.array(steps, np.int64)
        ids_all, starts = [], []
        for _, m, _ in tr:
            starts.append(len(ids_all)); ids_all += msg_ids(m)
        starts.append(len(ids_all)); ids_all = np.array(ids_all, np.int64); starts = np.array(starts, np.int64)
        torch.manual_seed(SEED)
        model = Chain(MSG_V, N, H); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        for ep in range(EPOCHS):
            perm = np.random.default_rng(ep).permutation(len(steps))
            for b in range(0, len(perm), 2048):
                e = steps[perm[b:b + 2048]]
                segs = [ids_all[starts[p]:starts[p + 1]] for p in e[:, 0]]
                off = np.cumsum([0] + [len(x) for x in segs[:-1]]); t = torch.from_numpy(e)
                z = model(torch.from_numpy(np.concatenate(segs)), torch.from_numpy(off), t[:, 1], t[:, 2])
                loss = torch.nn.functional.cross_entropy(z, t[:, 3])
                opt.zero_grad(); loss.backward(); opt.step()
        log(f"{name}: chainer on the top {N:,} phrases: {len(steps):,} training steps from replies built without unknown words, "
            f"loss {loss.item():.2f}")
        outs = []
        with torch.no_grad():
            for h_, m, r in test:
                n_cp = len({t for t in toks(m) if segN.can_copy(t, h_)})  # copy at most once per uncommon message word
                beams = [(0.0, [], START, START)]; done = []
                for step in range(25):
                    i, o = bags([m] * len(beams))
                    z = torch.log_softmax(model(i, o, torch.tensor([b[2] for b in beams]), torch.tensor([b[3] for b in beams])), 1)
                    cands = []
                    for bi, (lp, seq, p1, p2) in enumerate(beams):
                        zz = z[bi].clone()
                        if p1 < N:
                            zz[p1] = -1e9  # no phrase twice in a row
                        if seq.count(COPY) >= n_cp:
                            zz[COPY] = -1e9
                        for u in set(seq):
                            if u < N and seq.count(u) >= 2:
                                zz[u] = -1e9  # no phrase more than twice
                        if not seq:
                            zz[STOP] = -1e9
                        top = torch.topk(zz, 4)
                        for v, u in zip(top.values.tolist(), top.indices.tolist()):
                            cands.append((lp + v, seq + [u], u, p1))
                    cands.sort(key=lambda c: -c[0]); beams = []
                    for c in cands:
                        if c[2] == STOP:
                            done.append((c[0] / len(c[1]), c[1][:-1]))  # mean log-probability per piece
                        elif len(beams) < 4:
                            beams.append(c)
                    if not beams or (len(done) >= 4 and max(d[0] for d in done) > max(b[0] / (len(b[1]) + 1) for b in beams)):
                        break
                best = max(done)[1] if done else beams[0][1]
                out = []
                for u in best:
                    out += [None] if u == COPY else list(ranked[u])
                outs.append(out)
        score(f"phrases, top {N:,} ({model.n_par / 1e6:.1f}M params)", outs)

    print(f"\n  {name}: end to end on {len(test):,} held-out messages: is the reply close to what the person said?")
    for label, (acc, div, wl) in results.items():
        print(f"    {label:40s} {acc:6.1%}   (different replies {div:4.0%}, {wl:4.1f} words each)")
    print("\n  examples:")
    for j in range(8):
        h, m, r = test[j]
        print(f"    message: {m[:90]!r}\n      real:    {r[:90]!r}")
        for label, txt in examples[j]:
            print(f"      {label.split(' (')[0]:22s} {txt[:90]!r}")
    log(f"{name}: done in {time.time() - t0:.0f}s")


def main():
    torch.set_num_threads(THREADS)
    a = sys.argv[1:]
    while a:
        name, path = a[0], a[1]
        max_docs = int(a[2]) if len(a) > 2 and a[2].isdigit() else None
        a = a[3:] if max_docs else a[2:]
        run(name, load(path, max_docs))
        print()


if __name__ == "__main__":
    main()
