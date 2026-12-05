#!/usr/bin/env python3
"""Smarter templates: typed slots. Words rarer than the N most common become a slot for their kind of word
({place}, {food}, {time}...), with the kinds found by counting (words used in the same contexts are one kind). Words
repeated from the conversation stay copy slots. One template now covers many replies:

  "I'm going to Paris next week."  ->  "i'm going to {kind 12} next {kind 40}"

A slot is filled by a chooser that picks the exact word from its kind (message words + the slot's kind + the template
words on each side of it -> word), so nothing is written freely: every word comes from a closed list. Copy slots are
assumed filled with the right words, as in chat/smart_templates.py. Three measures for held-out replies (up to 3
sentence parts, each part's template among the top T):
  shell     every part's template form (with slots) is close to a top-T template (as loose as before, or looser)
  exact     ... and every typed slot of the reply's own form is filled with exactly the person's word (strict)
  built     the reply is built from each part's template (its most common form) with the filler's words, and each built
            part is as close to the real one (rarity-weighted cosine >= 0.5) as a plain template's members are to it.
            The same test for every row, slots or not: the fair comparison.

Same corpora, split and grouping as chat/scale_templates.py.
  python3 -I chat/smarter_templates.py dailydialog chat_docs.txt [soda10k soda_docs.txt 10000]
"""
import collections, os, re, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import Grouper, load, WORD, SEED, log  # noqa: E402
from combine_templates import sentences  # noqa: E402

LITERAL_N = (100, 300, 1000, 3000)  # the N most common words stay as they are
T_GRID = (300, 3000, 10000)
KINDS = int(os.environ.get("KINDS", 200))
SIM = 0.5
COPY, OOV = "xcopyx", "xunknownx"


def kind_name(i):  # letters only, so the grouping key keeps it as one word
    return "xk" + "".join(chr(97 + int(d)) for d in str(i)) + "x"


def kind_id(tok):  # inverse of kind_name
    return int(tok[2:-1].translate(str.maketrans("abcdefghij", "0123456789")))


def toks(text):
    return WORD.findall(re.sub(r"\d+", "#", text.lower()))


def word_kinds(texts, n_kinds):
    """Kinds of words by counting: each word's left and right neighbours (among the 1,000 most common words), weighted
    by PPMI, reduced to 100 numbers by SVD, then k-means. Words seen fewer than 3 times get no kind."""
    cnt = collections.Counter(t for x in texts for t in toks(x))
    vocab = [w for w, c in cnt.most_common() if c >= 3]
    vid = {w: i for i, w in enumerate(vocab)}
    ctx = {w: i for i, w in enumerate(vocab[:1000])}
    M = np.zeros((len(vocab), 2000), np.float32)
    for x in texts:
        t = toks(x)
        for a, b in zip(t, t[1:]):
            if a in vid and b in ctx: M[vid[a], 1000 + ctx[b]] += 1  # right neighbour
            if b in vid and a in ctx: M[vid[b], ctx[a]] += 1  # left neighbour
    tot = M.sum(); pw = M.sum(1, keepdims=True) / tot; pc = M.sum(0, keepdims=True) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.maximum(np.log((M / tot) / (pw * pc)), 0)
    P = np.nan_to_num(P)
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


def abstract(text, source, literal, kind, copy=True, typed=True):
    """Template form of a sentence, its typed slots [(kind, word, left, right)] and the words its copy slots stand for.
    Literal words stay; other words repeated from the conversation become a copy slot; the rest become a slot for their
    kind (typed), or stay as they are (not typed). With typed slots, a word too rare to have a kind cannot be filled."""
    have = set(toks(source)) if copy else set()
    out, slots, copied = [], [], []
    for t in toks(text):
        if t in literal or t == "#":
            out.append(t)
        elif t in have and len(t) > 1:
            copied.append(t)
            if not out or out[-1] != COPY:
                out.append(COPY)
        elif not typed:
            out.append(t)
        elif t in kind:
            slots.append([kind[t], t, len(out)]); out.append(kind_name(kind[t]))
        else:
            slots.append([-1, t, len(out)]); out.append(OOV)
    nb = lambda i: (out[i - 1] if i > 0 else "<s>", out[i + 1] if i + 1 < len(out) else "</s>")
    return " ".join(out), [(k, w) + nb(i) for k, w, i in slots], copied


class Filler(torch.nn.Module):
    """Message words + the slot's kind + the template words left and right of it -> a word of that kind."""
    def __init__(self, V, n_nb, n_kinds, n_words, H=256):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.kind = torch.nn.Embedding(n_kinds, H)
        self.left = torch.nn.Embedding(n_nb, H)
        self.right = torch.nn.Embedding(n_nb, H)
        self.out = torch.nn.Linear(H, n_words)
        self.n_par = (V + 1) * H + n_kinds * H + 2 * n_nb * H + H * n_words + n_words

    def forward(self, idx, off, k, lt, rt):
        return self.out(torch.tanh(self.emb(idx, off) + self.kind(k) + self.left(lt) + self.right(rt)))


def run(name, convs):
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    def triples(ids):
        return [(" ".join(c[:k + 1]), c[k], c[k + 1]) for i, c in enumerate(convs) if i in ids for k in range(len(c) - 1)]
    tr, te = triples(set(range(len(convs))) - held), triples(held)
    kind, vocab = word_kinds([m for _, m, _ in tr] + [r for _, _, r in tr], KINDS)
    rank = {w: i for i, w in enumerate(vocab)}
    log(f"{name}: {len(tr):,} training replies, {len(te):,} held out; {len(vocab):,} words sorted into {KINDS} kinds")
    by_kind = collections.defaultdict(list)
    for w, k in kind.items():
        by_kind[k].append(w)
    for w in ("paris", "monday", "pizza", "doctor", "happy", "sister", "car"):
        if w in kind:
            k = kind[w]
            print(f"      kind of {w!r:9s} ({len(by_kind[k]):,} words): " + ", ".join(sorted(by_kind[k], key=lambda x: rank[x])[:14]))

    words_all = sorted(kind, key=lambda w: rank[w]); wid = {w: i for i, w in enumerate(words_all)}
    msg_vocab = {w: i for i, w in enumerate(vocab[:3000])}
    nbs = {w: i for i, w in enumerate(vocab[:3000] + [kind_name(k) for k in range(KINDS)] + [COPY, OOV, "#", "<s>", "</s>"])}
    nb_id = lambda t: nbs.get(t, len(nbs))
    members = torch.zeros(KINDS, len(words_all), dtype=torch.bool)
    for w, k in kind.items():
        members[k, wid[w]] = True
    def bag(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += sorted({msg_vocab[w] for w in toks(m) if w in msg_vocab}) or [3000]
        return torch.tensor(idx), torch.tensor(off)
    def batch_logits(f, jobs, allowed):  # jobs: (message, kind, left, right)
        i, o = bag([j[0] for j in jobs]); k = torch.tensor([j[1] for j in jobs])
        z = f(i, o, k, torch.tensor([nb_id(j[2]) for j in jobs]), torch.tensor([nb_id(j[3]) for j in jobs]))
        return z.masked_fill(~(members[k] & allowed[None, :]), -1e9)
    def train_filler(ex, allowed):
        torch.manual_seed(SEED)
        f = Filler(3000, len(nbs) + 1, KINDS, len(words_all))
        opt = torch.optim.Adam(f.parameters(), lr=3e-3)
        for ep in range(4):
            perm = np.random.default_rng(ep).permutation(len(ex))
            for b in range(0, len(perm), 1024):
                bt = [ex[i] for i in perm[b:b + 1024]]
                loss = torch.nn.functional.cross_entropy(batch_logits(f, bt, allowed), torch.tensor([wid[j[4]] for j in bt]))
                opt.zero_grad(); loss.backward(); opt.step()
        return f
    def picks(f, jobs, allowed):
        out = []
        with torch.no_grad():
            for b in range(0, len(jobs), 2048):
                out += [words_all[x] for x in batch_logits(f, jobs[b:b + 2048], allowed).argmax(1).tolist()]
        return out

    # the fair closeness test: rarity-weighted bag-of-words cosine, weights from the plain training sentences
    df = collections.Counter(w for _, _, r in tr for p in sentences(r) for w in set(toks(p)))
    n_sent = sum(1 for _, _, r in tr for _ in sentences(r))
    idf = lambda w: np.log(n_sent / df.get(w, 1)) + 1
    def close(a, b):
        ca, cb = collections.Counter(a), collections.Counter(b)
        dot = sum(ca[w] * cb[w] * idf(w) ** 2 for w in ca if w in cb)
        na = np.sqrt(sum((c * idf(w)) ** 2 for w, c in ca.items())); nb_ = np.sqrt(sum((c * idf(w)) ** 2 for w, c in cb.items()))
        return na > 0 and nb_ > 0 and dot / (na * nb_) >= SIM

    print(f"\n  {name}: share of held-out replies that can be produced (parts of up to 3 sentences; copy slots from the conversation)")
    print(f"    {'':>28s} {'slots/reply':>11s} {'slot word right':>15s}" +
          "".join(f"{'T ' + format(T, ',') + ': shell':>18s}{'exact':>7s}{'built':>7s}" for T in T_GRID))
    rows = [("plain (no slots)", None, False, False, None), ("copy slots only", set(vocab[:150]), True, False, None)]
    rows += [(f"copy + typed, {N:,} literal", set(vocab[:N]), True, True, N) for N in LITERAL_N]
    for label, literal, copy, typed, N in rows:
        def units(data, test):
            out = []
            for h, m, r in data:
                ps = sentences(r)
                if test and (len(ps) > 3 or not ps):
                    out.append(None); continue
                out.append([(" ".join(toks(p)), [], []) if literal is None else abstract(p, h, literal, kind, copy, typed) for p in ps])
            return out
        u_tr, u_te = units(tr, False), units(te, True)
        keys = collections.Counter(a for us in u_tr for a, _, _ in us)
        g = Grouper(keys); n_groups = g.cluster(keys)
        parts = [(i, j) for i, us in enumerate(u_te) if us for j in range(len(us))]
        rk = dict(zip(parts, g.ranks([u_te[i][j][0] for i, j in parts])))

        allowed = torch.tensor([rank[w] >= (N or 0) for w in words_all])
        f = None
        if typed:
            ex = [(m, k, lt, rt, w) for (h, m, r), us in zip(tr, u_tr) for _, ss, _ in us for k, w, lt, rt in ss
                  if k >= 0 and w in wid and rank[w] >= N]
            f = train_filler(ex, allowed)
        # exact: the reply's own typed slots filled with exactly the person's words
        own = [(i, (te[i][1], k, lt, rt, w)) for i, us in enumerate(u_te) if us for _, ss, _ in us for k, w, lt, rt in ss]
        fillable = [(i, j) for i, j in own if j[1] >= 0 and j[4] in wid]
        got = picks(f, [j for _, j in fillable], allowed) if f and fillable else []
        right = collections.Counter(i for (i, j), p in zip(fillable, got) if p == j[4])
        need = collections.Counter(i for i, _ in own)
        exact = np.array([us is not None and right[i] == need[i] for i, us in enumerate(u_te)])
        # built: each part from its template's most common form, slots filled by the filler, copy slots by the real words
        lead = {}
        for (i, j), r in rk.items():
            if r >= 0:
                lead[i, j] = g.example[r].split()
        jobs = [((i, j), q, (te[i][1], kind_id(t),
                             toks_[q - 1] if q else "<s>", toks_[q + 1] if q + 1 < len(toks_) else "</s>"))
                for (i, j), toks_ in lead.items() for q, t in enumerate(toks_) if t.startswith("xk")]
        got_l = dict(zip([(ij, q) for ij, q, _ in jobs], picks(f, [x for _, _, x in jobs], allowed))) if f and jobs else {}
        part_ok = {}
        for (i, j), toks_ in lead.items():
            built = []
            for q, t in enumerate(toks_):
                if t == COPY:
                    built += u_te[i][j][2]
                elif t.startswith("xk"):
                    built.append(got_l[(i, j), q])
                else:
                    built.append(t)
            part_ok[i, j] = close(built, toks(sentences(te[i][2])[j]))
        built_ok = np.array([us is not None and all(part_ok.get((i, j), False) for j in range(len(us))) for i, us in enumerate(u_te)])
        worst = np.array([max(rk[i, j] if rk[i, j] >= 0 else 10 ** 9 for j in range(len(us))) if us else 10 ** 9
                          for i, us in enumerate(u_te)])
        n_slots = np.mean([need[i] for i, us in enumerate(u_te) if us])
        acc = f"{sum(right.values()) / len(own):.1%}" if own else "-"
        row = f"    {label:>28s} {n_slots:11.1f} {acc:>15s}"
        for T in T_GRID:
            shell = worst < T
            row += f"{shell.mean():18.1%}{(shell & exact).mean():7.1%}{(shell & built_ok).mean():7.1%}"
        print(row + f"   ({n_groups:,} groups{'' if f is None else f'; filler {f.n_par:,} params, {len(ex):,} slot words'})", flush=True)
        if N == 300:
            pretty = lambda x: re.sub(r"xk([a-j]+)x", lambda mm: "{kind " + "".join(str(ord(c) - 97) for c in mm.group(1)) + "}", x).replace(COPY, "{copy}")
            print("      largest templates at 300 literal words: " + " | ".join(pretty(g.example[r]) for r in range(14)))
            shown = 0
            for (i, j), toks_ in lead.items():
                if j == 0 and len(u_te[i]) == 1 and any(t.startswith("xk") for t in toks_) and rk[i, j] < 3000 and shown < 8:
                    built = [u_te[i][j][2][0] if t == COPY and u_te[i][j][2] else got_l.get(((i, j), q), t) for q, t in enumerate(toks_)]
                    print(f"        {te[i][1][:55]!r} -> template {pretty(' '.join(toks_))!r} -> {' '.join(built)!r}   "
                          f"[{'close' if part_ok[i, j] else 'not close'}; real: {te[i][2][:60]!r}]")
                    shown += 1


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
