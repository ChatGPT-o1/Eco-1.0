#!/usr/bin/env python3
"""Coda 0 Cafe, the narrow-world test: can a ~1K-parameter model understand a small world?

The world is chat/cafe/world.md: one cafe, Coda is the barista. The data is conversations written by Haiku agents
("C: " customer, "B: " barista), one blank line between conversations.

1. Templates are found by counting, with no labels: in every barista reply the ordered items become {order} and prices
   {price}; replies sharing most of their words are grouped; the most frequent groups become the templates.
2. The chooser reads the customer's message (word groups and cue words, as in chat/templates.py) and, in the context
   models, which kind of thing the barista said last (one of a few context groups, also found by counting).
3. Test: 15% of each agent's conversations are held out. Accuracy is reported on all held-out messages and on those
   worded differently from every training message: that is the understanding test. Baselines: chance, always the most
   common template, the most common template after what the barista said last, and lookup (copy the template of the
   most similar training message; it needs every training message stored).

Writes chat/cafe/cafe.json (the best model of at most 1,000 parameters) for the page.
  python3 -I chat/cafe/train_cafe.py 'chat/cafe/data/*.txt'
"""
import collections, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import templates as T  # noqa: E402

ITEMS = set("""coffee coffees espresso espressos americano americanos latte lattes cappuccino cappuccinos mocha mochas
brew brews chai tea teas chocolate chocolates juice juices lemonade lemonades croissant croissants muffin muffins
bagel bagels sandwich sandwiches wrap wraps cookie cookies oatmeal oatmeals bread breads""".split())
MODS = set("small medium large iced hot decaf oat almond skim whole vanilla caramel orange blueberry banana egg turkey "
           "veggie plain cold drip green black chip".split())
TAIL = set("shot shots milk cream whipped whip syrup cheese".split())
JOIN = set("with and a an of no one two three four five six extra".split())
ORDER_WORD = "|".join(sorted(ITEMS | MODS, key=len, reverse=True))
ANY_WORD = "|".join(sorted(ITEMS | MODS | TAIL | JOIN, key=len, reverse=True))
RUN = re.compile(rf"\b(?:{ORDER_WORD})\b(?:(?:,?\s+|,\s*)(?:{ANY_WORD})\b)*", re.I)
PRICE = re.compile(r"\$\d+(?:\.\d{1,2})?")
TEMPLATE_MIN = int(os.environ.get("TEMPLATE_MIN", 25))  # a template needs this many training replies
SIM = float(os.environ.get("SIM", 0.5))  # replies join a group when this similar (cosine of rarity-weighted word counts)
BALANCE = os.environ.get("BALANCE", "0") == "1"  # weight rare templates up in training (more varied, less often right)
IDF = os.environ.get("IDF", "1") == "1"  # without rarity weights, common words (the, is) merge different answers


NOT_NAMES = set("""i thanks thank sure got it hi hello hey sorry yes no okay ok your the that this we you our a an and is for
to of on in good great morning afternoon evening have nice day welcome enjoy here coming right up one two corner cafe cornercafe
wifi card cash phone what can anything else size name order total sounds perfect awesome cool""".split())


def name_slots(reply, prev):
    """A capitalized word the barista repeats from the customer's last message (not the first word, not a menu or common
    word) is the customer's name: {name}. Neighbouring ones join (Mrs. Dunn)."""
    said = {t.lower().rstrip(".") for t in re.findall(r"[A-Za-z][A-Za-z'.-]*", prev)}
    spans = []
    for m in re.finditer(r"[A-Z][A-Za-z'-]*\.?", reply):
        w = m.group(0).rstrip(".").lower()
        if m.start() == 0 or len(w) < 2 or w not in said or w in NOT_NAMES or w in ITEMS | MODS | TAIL:
            continue
        end = m.end() if w in ("mr", "mrs", "ms", "dr") else m.start() + len(m.group(0).rstrip("."))
        if spans and reply[spans[-1][1]:m.start()].strip() in ("", "."):
            spans[-1][1] = end
        else:
            spans.append([m.start(), end])
    for a, b in reversed(spans):
        reply = reply[:a] + "{name}" + reply[b:]
    return reply


def delex(reply, fills=None, prev=""):
    """The barista reply with the ordered items as {order}, prices as {price} and the customer's name as {name} (prev is
    the customer's message before it); the wifi password is kept. fills, if given, collects what each slot replaced."""
    original = reply
    s = name_slots(reply, prev).replace("coffee123", "\x01")

    def run(m):
        words = re.findall(r"[A-Za-z]+", m.group(0))
        while words and words[-1].lower() in JOIN:  # do not swallow a trailing "and" / "a"
            words.pop()
        if not any(w.lower() in ITEMS for w in words):
            return m.group(0)
        # keep what came after the trimmed words (", " "and a" ...) by cutting the match at the last kept word
        text = m.group(0)
        cut = 0
        for w in words:
            cut = text.lower().index(w.lower(), cut) + len(w)
        return "{order}" + text[cut:]
    s = RUN.sub(run, s)
    s = PRICE.sub("{price}", s)
    s = re.sub(r"\{order\}(?:,?\s+(?:and\s+)?(?:an?\s+)?\{order\})+", "{order}", s)
    s = s.replace("\x01", "coffee123")
    if fills is not None:  # what each slot stands for, read back by aligning the reply with its delexicalized form
        pat = "^" + re.escape(s)
        for slot in ("{order}", "{price}", "{name}"):
            pat = pat.replace(re.escape(slot), "(.+?)")
        m = re.match(pat + "$", original)
        fills.extend(m.groups() if m else [])
    return s


def fix_constant_slots(rep, originals):
    """A slot that stands for the same words in most replies of a template (+$0.75 for oat milk, "coffee" in "any coffee
    drink can be decaf") is a fixed fact, not the customer's order: put the words back."""
    fills = []
    for p, r in originals:
        f = []
        if delex(r, f, p) == rep and f:
            fills.append(f)
    if not fills:
        return rep
    n = rep.count("{order}") + rep.count("{price}") + rep.count("{name}")
    out, parts = rep, re.split(r"(\{order\}|\{price\}|\{name\})", rep)
    slot = 0
    for i, part in enumerate(parts):
        if part == "{name}":
            slot += 1
        elif part in ("{order}", "{price}"):
            c = collections.Counter(f[slot] for f in fills if len(f) == n)
            if c and c.most_common(1)[0][1] >= (0.7 if part == "{price}" else 0.9) * len(fills):
                parts[i] = c.most_common(1)[0][0]
            slot += 1
    out = "".join(parts)
    return out


def key(reply):
    """What replies are grouped by: lower-case words, digits as #."""
    return " ".join(re.findall(r"[a-z{}']+|#", re.sub(r"\d+", "#", reply.lower())))


def read(pattern):
    convs = []
    for path in sorted(glob.glob(pattern)):
        agent = os.path.basename(path).split("_")[0]
        for block in open(path, encoding="utf-8").read().replace("\r", "").split("\n\n"):
            lines = [l for l in block.strip().split("\n") if re.match(r"^[CB]: ", l)]
            if len(lines) >= 2 and all(l[0] == "CB"[i % 2] for i, l in enumerate(lines)):
                convs.append((agent, tuple(l[3:].strip() for l in lines)))
    seen, out = set(), []
    for a, c in convs:
        if c not in seen:
            seen.add(c); out.append((a, c))
    return out, len(convs)


def find_templates(replies):
    """Leader clustering of delexicalized replies ((customer message, reply) pairs), most frequent first.
    Returns group_of(key) and the key counts."""
    keys = collections.Counter(key(delex(r, prev=p)) for p, r in replies)
    vocab = sorted({w for k in keys for w in k.split()})
    wid = {w: i for i, w in enumerate(vocab)}
    df = collections.Counter(w for k in keys for w in set(k.split()))
    idf = np.array([np.log(len(keys) / df[w]) + 1 if IDF else 1.0 for w in vocab])
    def vec(k):
        v = np.zeros(len(vocab))
        for w in k.split():
            if w in wid:
                v[wid[w]] += 1
        v *= idf
        return v / (np.linalg.norm(v) or 1)
    leaders, assign = [], {}
    L = np.zeros((0, len(vocab)))
    for k, _ in keys.most_common():
        v = vec(k)
        if len(leaders):
            sims = L @ v
            j = int(sims.argmax())
            if sims[j] >= SIM:
                assign[k] = j
                continue
        assign[k] = len(leaders); leaders.append(k); L = np.vstack([L, v])

    def group_of(k):  # a new reply (held out) joins its most similar group, if similar enough
        if k in assign:
            return assign[k]
        sims = L @ vec(k)
        j = int(sims.argmax())
        return j if sims[j] >= SIM else None
    return group_of, keys


def ctx_groups(train, K, n_ctx, seed=0):
    """Contexts (what the barista said last) with similar next-template profiles go in one group; counted, not learned."""
    ctxs = sorted({c for c, _, _ in train}, key=str)
    M = np.zeros((len(ctxs), K)); cid = {c: i for i, c in enumerate(ctxs)}
    for c, _, y in train:
        M[cid[c], y] += 1
    prior = M.sum(0) / M.sum()
    P = np.log((M + 5 * prior) / (M.sum(1, keepdims=True) + 5) / np.maximum(prior, 1e-9))
    rng = np.random.default_rng(seed)
    n_ctx = min(n_ctx, len(ctxs))
    C = P[rng.choice(len(P), n_ctx, replace=False)]
    for _ in range(40):
        a = ((P[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        for g in range(n_ctx):
            if (a == g).any(): C[g] = P[a == g].mean(0)
    return {c: int(a[cid[c]]) for c in ctxs}, n_ctx


def words(m):
    return frozenset(T.WORD.findall(m.lower()))


def main():
    convs, raw = read(sys.argv[1])
    agents = sorted({a for a, _ in convs})
    rng = np.random.default_rng(0)
    held = set()
    for a in agents:
        idx = [j for j in rng.permutation(len(convs)) if convs[j][0] == a]
        held |= set(idx[: max(1, len(idx) * 15 // 100)])
    tr_convs = [c for i, (_, c) in enumerate(convs) if i not in held]
    frac = float(os.environ.get("TRAIN_FRAC", 1))  # learning curves: the chooser learns from part of the training conversations
    tr_part = [tr_convs[i] for i in sorted(np.random.default_rng(1).permutation(len(tr_convs))[: int(len(tr_convs) * frac)])]
    te_convs = [c for i, (_, c) in enumerate(convs) if i in held]
    print(f"{raw:,} conversations from {len(agents)} agents, {len(convs):,} after removing exact duplicates; "
          f"{len(tr_convs):,} train, {len(te_convs):,} held out")

    # 1. templates, from the training replies only
    tr_replies = [(c[k - 1], c[k]) for c in tr_convs for k in range(1, len(c), 2)]
    group_of, keys = find_templates(tr_replies)
    size = collections.Counter()
    for k, n in keys.items():
        size[group_of(k)] += n
    kept = [g for g, n in size.most_common() if n >= TEMPLATE_MIN]
    gid = {g: i for i, g in enumerate(kept)}
    K = len(kept)
    texts = collections.defaultdict(collections.Counter)
    for p, r in tr_replies:
        d = delex(r, prev=p)
        g = group_of(key(d))
        if g in gid:
            texts[gid[g]][d] += 1
    tmpl = [fix_constant_slots(texts[i].most_common(1)[0][0], tr_replies) for i in range(K)]

    def template_of(msg, reply):
        return gid.get(group_of(key(delex(reply, prev=msg))))  # None: the reply fits no template

    def pairs(cs):
        out = []
        for c in cs:
            prev = "START"
            for k in range(0, len(c) - 1, 2):
                y = template_of(c[k], c[k + 1])
                out.append((prev, c[k], y))
                prev = y if y is not None else "OTHER"
        return out
    tr_all, te_all = pairs(tr_part), pairs(te_convs)  # the templates come from all training conversations either way
    train = [p for p in tr_all if p[2] is not None]
    test = [p for p in te_all if p[2] is not None]
    cover_tr, cover_te = len(train) / len(tr_all), len(test) / len(te_all)
    print(f"{K} templates (each used by at least {TEMPLATE_MIN} training replies) cover {cover_tr:.0%} of training "
          f"replies and {cover_te:.0%} of held-out replies; {len(train):,} training pairs, {len(test):,} held-out pairs")
    for i in range(K):
        print(f"  {i:3d} {size[kept[i]]:5d}  {tmpl[i]}")

    # "new wording": the message's known words (words that occur in training) form a set no training message has.
    # Unknown words alone (a customer's name) do not make a message new: a bare name is a pattern training has.
    vocab = {w for _, m, _ in train for w in words(m)}
    known = lambda m: " ".join(sorted(w for w in words(m) if w in vocab))
    seen = {known(m) for _, m, _ in train}
    new = np.array([known(m) not in seen for _, m, _ in test])
    yt = np.array([y for _, _, y in test])
    ytr = np.array([y for _, _, y in train])
    print(f"\nheld-out messages worded differently from every training message: {new.mean():.0%} ({new.sum():,})")
    rep = collections.defaultdict(collections.Counter)
    for c, m, y in train:
        rep[c, " ".join(sorted(words(m)))][y] += 1
    multi = [cnt for cnt in rep.values() if sum(cnt.values()) > 1]
    ceiling = sum(cnt.most_common(1)[0][1] for cnt in multi) / max(1, sum(sum(cnt.values()) for cnt in multi))
    print(f"ceiling: a message repeated in training (same words, same context) gets its most common template "
          f"{ceiling:.0%} of the time ({sum(sum(c.values()) for c in multi):,} replies)")
    by_agent = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for i, (a, c) in enumerate(convs):
        if i not in held:
            for prev, m, y in pairs([c]):
                if y is not None:
                    by_agent[prev, " ".join(sorted(words(m)))][a][y] += 1
    def agree(groups):
        groups = [g for g in groups if sum(g.values()) > 1]
        return sum(g.most_common(1)[0][1] for g in groups) / max(1, sum(sum(g.values()) for g in groups))
    within = agree(cnt for d in by_agent.values() for cnt in d.values())
    across = agree(sum(d.values(), collections.Counter()) for d in by_agent.values() if len(d) > 1)
    print(f"  the same message gets the same template {within:.0%} of the time within one agent, {across:.0%} across agents")

    def report(name, pred_scores=None, pred=None, params=""):
        if pred is None:
            pred = pred_scores.argmax(1)
        ok = pred == yt
        per = np.mean([ok[yt == k].mean() for k in range(K) if (yt == k).any()])
        top3 = "" if pred_scores is None else f"  top-3 {(np.argsort(-pred_scores, 1)[:, :3] == yt[:, None]).any(1).mean():5.1%}"
        r = {"all": float(ok.mean()), "new": float(ok[new].mean()), "seen": float(ok[~new].mean()), "per_template": float(per)}
        print(f"  {name:44s} {params:>8s}  all {r['all']:5.1%}  new wording {r['new']:5.1%}  seen {r['seen']:5.1%}"
              f"  per-template {per:5.1%}{top3}", flush=True)
        return r

    print("\nbaselines:")
    print(f"  {'chance':44s} {'':8s}  1 in {K} = {1 / K:.1%}")
    majority = np.bincount(ytr, minlength=K).argmax()
    report("always the most common template", pred=np.full(len(yt), majority), params="0")
    after = collections.defaultdict(collections.Counter)
    for c, _, y in train:
        after[c][y] += 1
    report("most common after what the barista said", pred=np.array([after[c].most_common(1)[0][0] if after[c] else majority
                                                                       for c, _, _ in test]), params="table")
    # lookup: the training message with the most words in common (Jaccard), same context preferred, then a vote
    index = collections.defaultdict(list)
    tr_words = [words(m) for _, m, _ in train]
    for i, ws in enumerate(tr_words):
        for w in ws:
            index[w].append(i)
    look = []
    for c, m, _ in test:
        ws = words(m)
        inter = collections.Counter(i for w in ws for i in index[w])
        if not inter:
            look.append(majority); continue
        score = {i: n / len(ws | tr_words[i]) + (0.001 if train[i][0] == c else 0) for i, n in inter.items()}
        best = max(score.values())
        look.append(collections.Counter(train[i][2] for i, s in score.items() if s >= best - 1e-9).most_common(1)[0][0])
    lookup = report("lookup (copy the most similar training message)", pred=np.array(look), params="all data")

    def budget_H(F, budget):
        return max(2, (budget - K) // (F + 1 + K))

    print("\nchoosers (mean of 3 training runs):")
    models = [("message only", 17, 16, 0, 1000), ("message + what the barista said last", 17, 16, 8, 1000),
              ("message + what the barista said last", 30, 24, 12, 3000), ("message + what the barista said last", 60, 40, 16, 10000),
              ("message + what the barista said last", 108, 64, 16, 30000)]
    tr_data = [(m, str(y)) for _, m, y in train]
    names = [str(k) for k in range(K)]
    results, ship = [], None
    for label, n_groups, n_cues, n_ctx, budget in models:
        groups = T.profile_groups(tr_data, n_groups, min_count=3, names=names)
        cues = T.pick_cues(tr_data, n_cues, names=names, min_df=10)
        cmap, n_ctx = ctx_groups(train, K, n_ctx) if n_ctx else ({}, 0)

        def feats(c, m):
            x = T.featurize_groups(m, groups, n_groups, cues)
            if not n_ctx:
                return x
            oh = np.zeros(n_ctx); oh[cmap.get(c, cmap.get("OTHER", 0))] = 1
            return np.concatenate([x, oh])
        X = np.stack([feats(c, m) for c, m, _ in train]); Xt = np.stack([feats(c, m) for c, m, _ in test])
        H = budget_H(X.shape[1], budget)
        runs = []
        for seed in range(3):
            P = T.train_mlp(X, ytr, K, H, seed=seed, balance=BALANCE)
            runs.append((P, T.mlp_scores(P, Xt)))
        n_par = sum(v.size for v in runs[0][0].values())
        accs = [(s.argmax(1) == yt).mean() for _, s in runs]
        P, S = runs[int(np.argsort(accs)[1])]  # the median run, for the page
        r = report(label, pred_scores=S, params=f"{n_par:,}")
        r.update({"name": label, "params": n_par, "spread": [float(min(accs)), float(max(accs))]})
        print(f"  {'':44s} {'':8s}  (all, 3 runs: {min(accs):.1%} to {max(accs):.1%})")
        results.append(r)
        if n_par <= 1000 and (ship is None or r["all"] > ship[0]["all"]):
            ship = (r, groups, n_groups, cues, cmap, n_ctx, P, n_par, label)

    r, groups, n_groups, cues, cmap, n_ctx, P, n_par, label = ship
    rnd = lambda a: np.round(a, 5).tolist()
    out = {"templates": tmpl, "groups": groups, "n_groups": n_groups, "cues": cues,
           "ctx": {str(k): v for k, v in cmap.items()}, "n_ctx": n_ctx, "params": n_par, "model": label,
           "hidden": {"W1": rnd(P["W1"]), "b1": rnd(P["b1"])}, "W": rnd(P["W2"]), "b": rnd(P["b2"]),
           "eval": {"all": round(r["all"], 4), "new": round(r["new"], 4), "chance": round(1 / K, 4),
                    "lookup_all": round(lookup["all"], 4), "ceiling": round(ceiling, 4), "lookup_new": round(lookup["new"], 4), "coverage": round(cover_te, 4)},
           "data": {"conversations": len(convs), "train_pairs": len(train), "test_pairs": len(test)}}
    json.dump(out, open(os.path.join(HERE, "cafe.json"), "w"), separators=(",", ":"))
    print(f"\nwrote chat/cafe/cafe.json: {label}, {n_par} parameters")


if __name__ == "__main__":
    main()
