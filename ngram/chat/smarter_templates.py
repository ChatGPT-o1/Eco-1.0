#!/usr/bin/env python3
"""Smarter templates: typed slots. Words rarer than the N most common become a slot for their kind of word
({place}, {food}, {colour}...), with the kinds found by counting (chat/word_kinds.py: words used in the same places are
one kind). Words repeated from the conversation stay copy slots. One template now covers many replies:

  "I'm going to Paris next week."  ->  "i'm going to {kind 12} next {kind 40}"

A slot is filled by a filler that picks the exact word from its kind (message words + the slot's kind + the template
words on each side of it -> word), so nothing is written freely: every word comes from a closed list. Copy slots are
assumed filled with the right words, as in chat/smart_templates.py. Three measures for held-out replies (up to 3
sentence parts, each part's template among the top T):
  shell     every part's template form (with slots) is close to a top-T template (as loose as before, or looser)
  exact     ... and every typed slot of the reply's own form is filled with exactly the person's word (strict)
  built     the reply is built from each part's template (its most common form) with the filler's words, and each built
            part is as close to the real one (rarity-weighted cosine >= 0.5) as a plain template's members are to it.
            The same test for every row, slots or not: the fair comparison.

Templates always come from the corpus's own training replies. With EXTRA=<path to SODA text>, the word kinds and the
filler also learn from ~1.7M turns of extra conversations in a slice of that file no test reads (chat/word_kinds.py).
  KINDS_FROM=old|new (default new), KINDS (default 200), EPOCHS (default 3), MAX_EX (most slot words per level),
  FINETUNE (passes over the corpus's own slot words after the mixed ones), SKIP_BASE=1, THREADS
  EXTRA=soda_docs.txt python3 -I chat/smarter_templates.py dailydialog chat_docs.txt [soda10k soda_docs.txt 10000]
"""
import collections, os, re, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import Grouper, load, WORD, SEED, log  # noqa: E402
from combine_templates import sentences  # noqa: E402
import word_kinds  # noqa: E402

LITERAL_N = (100, 300, 1000, 3000)  # the N most common words stay as they are
T_GRID = (300, 3000, 10000)
KINDS = int(os.environ.get("KINDS", 200))
KINDS_FROM = os.environ.get("KINDS_FROM", "new")
EXTRA = os.environ.get("EXTRA")
EPOCHS = int(os.environ.get("EPOCHS", 3))  # passes over corpus + extra slot words
FINETUNE = int(os.environ.get("FINETUNE", 0))  # then passes over the corpus's own slot words only
MAX_EX = int(os.environ.get("MAX_EX", 4_000_000))
SKIP_BASE = os.environ.get("SKIP_BASE") == "1"  # skip the plain and copy-only rows
THREADS = int(os.environ.get("THREADS", 4))
SIM = 0.5
MSG_V = 3000
COPY, OOV = "xcopyx", "xunknownx"


def kind_name(i):  # letters only, so the grouping key keeps it as one word
    return "xk" + "".join(chr(97 + int(d)) for d in str(i)) + "x"


def kind_id(tok):  # inverse of kind_name
    return int(tok[2:-1].translate(str.maketrans("abcdefghij", "0123456789")))


def toks(text):
    return WORD.findall(re.sub(r"\d+", "#", text.lower()))


def abstract(tokens, have, n_lit, rank, kind, typed=True):
    """Template form of a sentence (its tokens), its typed slots [(kind, word, left, right)] and the words its copy
    slots stand for. The n_lit most common words stay; other words found in `have` (the conversation so far) become a
    copy slot; the rest become a slot for their kind (typed), or stay as they are (not typed). With typed slots, a word
    too rare to have a kind becomes a slot that cannot be filled."""
    out, slots, copied = [], [], []
    for t in tokens:
        if t == "#" or rank.get(t, 1 << 30) < n_lit:
            out.append(t)
        elif t in have and len(t) > 1:
            copied.append(t)
            if not out or out[-1] != COPY:
                out.append(COPY)
        elif not typed:
            out.append(t)
        elif t in kind:
            slots.append((kind[t], t, len(out))); out.append(kind_name(kind[t]))
        else:
            slots.append((-1, t, len(out))); out.append(OOV)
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


def pairs_of(convs):
    """(words of the conversation so far, message, reply) for every reply, the word set built up as it goes."""
    for c in convs:
        have = set()
        for k in range(len(c) - 1):
            have |= set(toks(c[k]))
            yield have, c[k], c[k + 1]


def run(name, convs, extra):
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    train_c = [c for i, c in enumerate(convs) if i not in held]
    test_c = [c for i, c in enumerate(convs) if i in held]
    tr = [(set(h), m, r) for h, m, r in pairs_of(train_c)]
    te = [(set(h), m, r) for h, m, r in pairs_of(test_c)]
    train_text = [t for c in train_c for t in c]
    if KINDS_FROM == "old":
        kind, vocab = word_kinds.old_kinds(train_text, KINDS)
    else:
        kind, vocab = word_kinds.new_kinds(train_text, [t for c in extra for t in c], KINDS)
    rank = {w: i for i, w in enumerate(vocab)}
    log(f"{name}: {len(tr):,} training replies, {len(te):,} held out; {len(kind):,} words sorted into {KINDS} kinds "
        f"({KINDS_FROM} method{', with ' + format(sum(map(len, extra)), ',') + ' extra turns' if extra else ''})")
    word_kinds.show(kind, vocab)

    words_all = sorted(kind, key=lambda w: rank[w]); wid = {w: i for i, w in enumerate(words_all)}
    msg_vocab = {w: i for i, w in enumerate(vocab[:MSG_V])}
    nbs = {w: i for i, w in enumerate(vocab[:MSG_V] + [kind_name(k) for k in range(KINDS)] + [COPY, OOV, "#", "<s>", "</s>"])}
    nb_id = lambda t: nbs.get(t, len(nbs))
    members = torch.zeros(KINDS, len(words_all), dtype=torch.bool)
    for w, k in kind.items():
        members[k, wid[w]] = True
    def msg_ids(m):
        return sorted({msg_vocab[w] for w in toks(m) if w in msg_vocab}) or [MSG_V]

    # every typed slot in the training replies (corpus + extra conversations), for each level, made once
    levels = LITERAL_N
    def slot_examples(pairs):
        ids, starts, ex = [], [], {N: [] for N in levels}
        for p, (have, m, r) in enumerate(pairs):
            starts.append(len(ids)); ids += msg_ids(m)
            for part in sentences(r):
                t = toks(part)
                for N in levels:
                    for k, w, lt, rt in abstract(t, have, N, rank, kind)[1]:
                        if k >= 0 and w in wid:
                            ex[N].append((p, k, nb_id(lt), nb_id(rt), wid[w]))
        starts.append(len(ids))
        return np.array(ids, np.int64), np.array(starts, np.int64), {N: np.array(v, np.int64).reshape(-1, 5) for N, v in ex.items()}
    ids_c, st_c, ex_c = slot_examples(tr)
    ids_x, st_x, ex_x = slot_examples(pairs_of(extra)) if extra else (np.zeros(0, np.int64), np.zeros(1, np.int64), {N: np.zeros((0, 5), np.int64) for N in levels})
    # one table of message bags: extra pairs after the corpus's
    ids_all = np.concatenate([ids_c, ids_x]); st_all = np.concatenate([st_c[:-1], st_x + len(ids_c)])
    n_c = len(st_c) - 1
    log(f"{name}: slot words to learn from, by level: " + ", ".join(
        f"{N:,} literal: {len(ex_c[N]):,} corpus + {len(ex_x[N]):,} extra" for N in levels))

    def logits(f, idx, off, k, lt, rt, allowed):
        return f(idx, off, k, lt, rt).masked_fill(~(members[k] & allowed[None, :]), -1e9)
    def bag_batch(p):
        segs = [ids_all[st_all[i]:st_all[i + 1]] for i in p]
        off = np.cumsum([0] + [len(s) for s in segs[:-1]])
        return torch.from_numpy(np.concatenate(segs)), torch.from_numpy(off)
    def train_filler(N, allowed):
        ex = np.concatenate([ex_c[N], ex_x[N] + np.array([n_c, 0, 0, 0, 0])])
        if len(ex) > MAX_EX:
            ex = ex[np.random.default_rng(SEED).permutation(len(ex))[:MAX_EX]]
        torch.manual_seed(SEED)
        f = Filler(MSG_V, len(nbs) + 1, KINDS, len(words_all))
        opt = torch.optim.Adam(f.parameters(), lr=2e-3)
        bs = 2048
        for ep in range(EPOCHS + FINETUNE):
            data = ex if ep < EPOCHS else ex_c[N]  # finishing passes: the corpus's own replies only
            perm = np.random.default_rng(ep).permutation(len(data))
            for b in range(0, len(perm), bs):
                e = data[perm[b:b + bs]]
                i, o = bag_batch(e[:, 0]); t = torch.from_numpy(e)
                loss = torch.nn.functional.cross_entropy(logits(f, i, o, t[:, 1], t[:, 2], t[:, 3], allowed), t[:, 4])
                opt.zero_grad(); loss.backward(); opt.step()
            log(f"{name}: filler for {N:,} literal words, pass {ep + 1}/{EPOCHS + FINETUNE} done ({len(data):,} slot words)")
        return f, len(ex)
    def picks(f, jobs, allowed):  # jobs: (message, kind, left, right)
        out = []
        with torch.no_grad():
            for b in range(0, len(jobs), 2048):
                bt = jobs[b:b + 2048]
                segs = [msg_ids(j[0]) for j in bt]
                i = torch.tensor([x for s in segs for x in s]); o = torch.tensor(np.cumsum([0] + [len(s) for s in segs[:-1]]))
                z = logits(f, i, o, torch.tensor([j[1] for j in bt]), torch.tensor([nb_id(j[2]) for j in bt]),
                           torch.tensor([nb_id(j[3]) for j in bt]), allowed)
                out += [words_all[x] for x in z.argmax(1).tolist()]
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
    rows = [] if SKIP_BASE else [("plain (no slots)", None, False), ("copy slots only", 150, False)]
    rows += [(f"copy + typed, {N:,} literal", N, True) for N in LITERAL_N]
    for label, n_lit, typed in rows:
        def units(data, test):
            out = []
            for have, m, r in data:
                ps = sentences(r)
                if test and (len(ps) > 3 or not ps):
                    out.append(None); continue
                out.append([(" ".join(toks(p)), [], []) if n_lit is None else abstract(toks(p), have, n_lit, rank, kind, typed) for p in ps])
            return out
        u_tr, u_te = units(tr, False), units(te, True)
        keys = collections.Counter(a for us in u_tr for a, _, _ in us)
        g = Grouper(keys); n_groups = g.cluster(keys)
        parts = [(i, j) for i, us in enumerate(u_te) if us for j in range(len(us))]
        rk = dict(zip(parts, g.ranks([u_te[i][j][0] for i, j in parts])))

        allowed = torch.tensor([rank[w] >= (n_lit or 0) for w in words_all])
        f, n_ex = train_filler(n_lit, allowed) if typed else (None, 0)
        # exact: the reply's own typed slots filled with exactly the person's words
        own = [(i, (te[i][1], k, lt, rt, w)) for i, us in enumerate(u_te) if us for _, ss, _ in us for k, w, lt, rt in ss]
        fillable = [(i, j) for i, j in own if j[1] >= 0 and j[4] in wid]
        got = picks(f, [j for _, j in fillable], allowed) if f and fillable else []
        right = collections.Counter(i for (i, j), p in zip(fillable, got) if p == j[4])
        need = collections.Counter(i for i, _ in own)
        exact = np.array([us is not None and right[i] == need[i] for i, us in enumerate(u_te)])
        # built: each part from its template's most common form, slots filled by the filler, copy slots by the real words
        lead = {ij: g.example[r].split() for ij, r in rk.items() if r >= 0}
        jobs = [((i, j), q, (te[i][1], kind_id(t), tk[q - 1] if q else "<s>", tk[q + 1] if q + 1 < len(tk) else "</s>"))
                for (i, j), tk in lead.items() for q, t in enumerate(tk) if t.startswith("xk")]
        got_l = dict(zip([(ij, q) for ij, q, _ in jobs], picks(f, [x for _, _, x in jobs], allowed))) if f and jobs else {}
        part_ok, built_txt = {}, {}
        for (i, j), tk in lead.items():
            built = []
            for q, t in enumerate(tk):
                if t == COPY:
                    built += u_te[i][j][2]
                elif t.startswith("xk"):
                    built.append(got_l[(i, j), q])
                else:
                    built.append(t)
            part_ok[i, j] = close(built, toks(sentences(te[i][2])[j]))
            built_txt[i, j] = built
        built_ok = np.array([us is not None and all(part_ok.get((i, j), False) for j in range(len(us))) for i, us in enumerate(u_te)])
        worst = np.array([max(rk[i, j] if rk[i, j] >= 0 else 10 ** 9 for j in range(len(us))) if us else 10 ** 9
                          for i, us in enumerate(u_te)])
        n_slots = np.mean([need[i] for i, us in enumerate(u_te) if us])
        acc = f"{sum(right.values()) / len(own):.1%}" if own else "-"
        row = f"    {label:>28s} {n_slots:11.1f} {acc:>15s}"
        for T in T_GRID:
            shell = worst < T
            row += f"{shell.mean():18.1%}{(shell & exact).mean():7.1%}{(shell & built_ok).mean():7.1%}"
        print(row + f"   ({n_groups:,} groups{'' if f is None else f'; filler {f.n_par:,} params, {n_ex:,} slot words x {EPOCHS}' + (f', then corpus only x {FINETUNE}' if FINETUNE else '')})", flush=True)
        if n_lit == 300:
            pretty = lambda x: re.sub(r"xk([a-j]+)x", lambda mm: "{kind " + "".join(str(ord(c) - 97) for c in mm.group(1)) + "}", x).replace(COPY, "{copy}")
            print("      largest templates at 300 literal words: " + " | ".join(pretty(g.example[r]) for r in range(14)))
            shown = 0
            for (i, j), tk in lead.items():
                if j == 0 and len(u_te[i]) == 1 and any(t.startswith("xk") for t in tk) and rk[i, j] < 3000 and shown < 10:
                    print(f"        {te[i][1][:55]!r} -> {pretty(' '.join(tk))!r} -> {' '.join(built_txt[i, j])!r}   "
                          f"[{'close' if part_ok[i, j] else 'not close'}; real: {te[i][2][:60]!r}]")
                    shown += 1


def main():
    torch.set_num_threads(THREADS)
    extra = word_kinds.extra_convs(EXTRA) if EXTRA else []
    a = sys.argv[1:]
    while a:
        name, path = a[0], a[1]
        max_docs = int(a[2]) if len(a) > 2 and a[2].isdigit() else None
        a = a[3:] if max_docs else a[2:]
        run(name, load(path, max_docs), extra)
        print()


if __name__ == "__main__":
    main()
