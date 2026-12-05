#!/usr/bin/env python3
"""Smarter templates: typed slots. Words rarer than the N most common become a slot for their kind of word
({place}, {food}, {time}...), with the kinds found by counting (words used in the same contexts are one kind). Words
repeated from the conversation stay copy slots. One template now covers many replies:

  "I'm going to Paris next week."  ->  "i'm going to {kind 12} next {kind 40}"

A slot is filled by a chooser that picks the exact word from its kind (message words + kind -> word), so nothing is
written freely: every word comes from a closed list. A held-out reply counts as producible only if its parts (up to 3
sentences) are among the top T templates AND every typed slot is filled with exactly the word the person used
(copy slots are assumed filled right).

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
KINDS = 200
COPY, OOV = "xcopyx", "xunknownx"


def kind_name(i):  # letters only, so the grouping key keeps it as one word
    return "xk" + "".join(chr(97 + int(d)) for d in str(i)) + "x"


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
    """Template form of a sentence and the typed slots it needs filled: [(kind, word)].
    Literal words stay; other words repeated from the conversation become a copy slot; the rest become a slot for their
    kind (typed), or stay as they are (not typed). With typed slots, a word too rare to have a kind cannot be filled."""
    have = set(toks(source)) if copy else set()
    out, slots = [], []
    for t in toks(text):
        if t in literal or t == "#":
            out.append(t)
        elif t in have and len(t) > 1:
            if not out or out[-1] != COPY:
                out.append(COPY)
        elif not typed:
            out.append(t)
        elif t in kind:
            out.append(kind_name(kind[t])); slots.append((kind[t], t))
        else:
            out.append(OOV); slots.append((-1, t))
    return " ".join(out), slots


class Filler(torch.nn.Module):
    """Message words + the slot's kind -> a word of that kind."""
    def __init__(self, V, n_kinds, n_words, H=256):
        super().__init__()
        self.emb = torch.nn.EmbeddingBag(V + 1, H, mode="sum", padding_idx=V)
        self.kind = torch.nn.Embedding(n_kinds, H)
        self.out = torch.nn.Linear(H, n_words)
        self.n_par = (V + 1) * H + n_kinds * H + H * n_words + n_words

    def forward(self, idx, off, k):
        return self.out(torch.tanh(self.emb(idx, off) + self.kind(k)))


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

    # the slot filler, trained once on every typed slot of the training replies (all levels use it)
    words_all = sorted(kind, key=lambda w: rank[w]); wid = {w: i for i, w in enumerate(words_all)}
    msg_vocab = {w: i for i, w in enumerate(vocab[:3000])}
    members = torch.zeros(KINDS, len(words_all), dtype=torch.bool)
    for w, k in kind.items():
        members[k, wid[w]] = True
    def bag(ms):
        idx, off = [], []
        for m in ms:
            off.append(len(idx)); idx += sorted({msg_vocab[w] for w in toks(m) if w in msg_vocab}) or [3000]
        return torch.tensor(idx), torch.tensor(off)
    ex = [(m, kind[w], wid[w]) for _, m, r in tr for w in toks(r) if w in kind and rank[w] >= LITERAL_N[0]]
    torch.manual_seed(SEED)
    filler = Filler(3000, KINDS, len(words_all))
    opt = torch.optim.Adam(filler.parameters(), lr=3e-3)
    for ep in range(3):
        perm = np.random.default_rng(ep).permutation(len(ex))
        for b in range(0, len(perm), 1024):
            batch = [ex[i] for i in perm[b:b + 1024]]
            i, o = bag([m for m, _, _ in batch]); k = torch.tensor([x[1] for x in batch]); y = torch.tensor([x[2] for x in batch])
            z = filler(i, o, k).masked_fill(~members[k], -1e9)
            loss = torch.nn.functional.cross_entropy(z, y)
            opt.zero_grad(); loss.backward(); opt.step()
    log(f"{name}: slot filler trained on {len(ex):,} slot words ({filler.n_par:,} params)")

    def fill_all(msgs, slot_lists, N):
        """For each reply: is every typed slot filled with exactly the person's word (the filler choosing among the words
        of the slot's kind that are not literal at this level)? Also counts slot words right / all slot words."""
        not_lit = torch.tensor([rank[w] >= N for w in words_all])
        jobs = [(r, m, k, wid[w]) for r, (m, ss) in enumerate(zip(msgs, slot_lists)) for k, w in ss if k >= 0 and w in wid]
        good = np.zeros(len(msgs), int)
        with torch.no_grad():
            for b in range(0, len(jobs), 2048):
                bt = jobs[b:b + 2048]
                i, o = bag([m for _, m, _, _ in bt]); k = torch.tensor([x[2] for x in bt])
                z = filler(i, o, k).masked_fill(~(members[k] & not_lit[None, :]), -1e9)
                ok = (z.argmax(1) == torch.tensor([x[3] for x in bt])).numpy()
                np.add.at(good, [x[0] for x in bt], ok)
        need = np.array([len(ss) for ss in slot_lists])
        return good == need, good, need

    print(f"\n  {name}: share of held-out replies that can be produced (parts of up to 3 sentences; copy slots from the conversation)")
    print(f"    {'':>28s} {'slots per reply':>16s} {'slot word right':>16s}" +
          "".join(f"{'shell ' + format(T, ','):>13s}{'+ slots':>10s}" for T in T_GRID))
    rows = [("plain (no slots)", set(), False, False, None), ("copy slots only", set(vocab[:150]), True, False, None)]
    rows += [(f"copy + typed, {N:,} literal", set(vocab[:N]), True, True, N) for N in LITERAL_N]
    for label, literal, copy, typed, N in rows:
        lit = literal if copy or typed else None
        def units(data, test):
            out = []
            for h, m, r in data:
                ps = sentences(r)
                if test and len(ps) > 3:
                    out.append(None); continue
                out.append([(" ".join(toks(p)), []) if lit is None else abstract(p, h, literal, kind, copy, typed) for p in ps])
            return out
        u_tr, u_te = units(tr, False), units(te, True)
        keys = collections.Counter(a for us in u_tr for a, _ in us)
        g = Grouper(keys); n_groups = g.cluster(keys)
        flat = [a for us in u_te if us for a, _ in us]
        rk = g.ranks(flat)
        worst, slot_lists, j = [], [], 0
        for us in u_te:
            if not us:
                worst.append(10 ** 9); slot_lists.append([(-1, "")]); continue
            rr = rk[j:j + len(us)]; j += len(us)
            worst.append(rr.max() if (rr >= 0).all() else 10 ** 9)
            slot_lists.append([x for _, ss in us for x in ss])
        worst = np.array(worst)
        fills, good, need = fill_all([m for _, m, _ in te], slot_lists, N or 0)
        real = np.array([us is not None for us in u_te])
        right, tot = good[real].sum(), need[real].sum()
        n_slots = need[real].mean()
        row = f"    {label:>28s} {n_slots:16.1f} {(f'{right / tot:.1%}' if tot else '-'):>16s}"
        for T in T_GRID:
            shell = worst < T
            row += f"{shell.mean():13.1%}{(shell & fills).mean():10.1%}"
        print(row + f"   ({n_groups:,} groups)", flush=True)
        if N == 300:
            print("      largest templates at 300 literal words: " + " | ".join(
                re.sub(r"xk([a-j]+)x", lambda mm: "{kind " + "".join(str(ord(c) - 97) for c in mm.group(1)) + "}", g.example[r]).replace(COPY, "{copy}")
                for r in range(14)))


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
