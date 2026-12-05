#!/usr/bin/env python3
"""Coda 0 Chat, template edition: a tiny model chooses one of a fixed set of reply templates.

1. Every reply in DailyDialog is labelled with an intent by simple rules on the reply's own words (THANKS, BYE,
   ASK_WHY, ...). Replies that match no rule are left out.
2. The chooser sees only the incoming message, as features: which of a few cue words it contains (picked by counting, not
   learned), a question mark, its length and is a softmax over the intents: params = inputs x intents + intents. Smaller budgets use
   fewer cue words.
3. Some templates have a {topic} slot, filled at reply time with the rarest word of the message.

Trains several sizes, prints held-out accuracy for each, and writes chat/templates.json (the 1K model) for the page.
  python3 -I chat/templates.py chat_docs.txt
"""
import json, os, re, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# (intent, rule on the real reply, template). Rules are tried in order; the first match labels the reply.
INTENTS = [
    ("GREET", r"^(hi|hello|hey|good (morning|afternoon|evening))\b", "Hi! How are you?"),
    ("FINE", r"^(i'm|i am) (fine|good|great|ok|okay|well|doing well)|^(fine|not bad|pretty good|very well)\b", "I'm fine, thanks. And you?"),
    ("THANKS", r"^thank", "Thank you!"),
    ("WELCOME", r"you're welcome|you are welcome|don't mention it|my pleasure|^not at all", "You're welcome."),
    ("BYE", r"\b(bye|goodbye|see you)\b", "Bye! See you later."),
    ("SORRY", r"^(oh, )?(i'm |i am )?sorry", "I'm sorry to hear that."),
    ("CONGRATS", r"congratulations|good for you|i'm (so )?(glad|happy) (to hear|for you)", "Congratulations! I'm happy for you."),
    ("GREAT", r"^(that )?(sounds|that's|that is) (good|great|wonderful|terrific|nice|fun)|good idea|great idea", "That sounds great!"),
    ("WHAT_HAPPENED", r"what happened|what's wrong|what is wrong|what's the matter|what's the problem|what's up", "What's wrong? What happened?"),
    ("REALLY", r"^really\b|what do you mean|are you serious|are you sure|^you're kidding", "Really? What do you mean?"),
    ("WHY", r"^why\b|^how come", "Why do you say that?"),
    ("DONT_KNOW", r"i don't know|no idea|i'm not sure|not sure", "I'm not sure, to be honest."),
    ("HOPE", r"^i hope so|^i think so|^i guess so", "I think so."),
    ("HERE", r"^(ok\.? |okay\.? )?here (you are|you go|it is)", "Here you are."),
    ("LOVE_TO", r"^i'd (love|like) to|^i would (love|like) to|^that would be (nice|great)", "I'd love to."),
    ("LETS", r"^let's|^why not\b|^how about", "Why not? Let's do it."),
    ("PRICE", r"how much", "How much does it cost?"),
    ("WHEN", r"^when\b|what time", "What time works for you?"),
    ("WHERE", r"^where\b", "Where would you like to go?"),
    ("HOW", r"^how (do|did|can|is|was|does|long|many)\b", "How did it go?"),
    ("SURE", r"^(sure|of course|certainly|ok|okay|all right|alright|no problem)\b", "Sure, no problem."),
    ("YES", r"^(yes|yeah|yep|right|that's right|exactly|i do|it is)\b", "Yes, that's right."),
    ("NO", r"^(no|nope|not really|i don't think so)\b", "No, I don't think so."),
    ("OPINION", r"^i think\b|^in my opinion|^i believe", "I think {topic} is a good idea."),
    ("ASK_TOPIC", None, "What kind of {topic} do you mean?"),   # a question that reuses a word of the message
    ("TELL_TOPIC", None, "Tell me more about {topic}."),        # a statement that reuses a word of the message
    ("ASK_OTHER", r"\?$", "What do you think?"),
]
RULES = [(n, re.compile(r, re.I) if r else None) for n, r, _ in INTENTS]
NAMES = [n for n, _, _ in INTENTS]
WORD = re.compile(r"[a-z']+")


def fnv(s):
    h = 2166136261
    for b in s.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def label(msg, reply, common):
    r = reply.strip()
    for name, rule in RULES:
        if rule is not None:
            if rule.search(r):
                return name
        else:
            shared = {w for w in WORD.findall(r.lower()) if w not in common} & set(WORD.findall(msg.lower()))
            if shared and (name == "ASK_TOPIC") == r.endswith("?"):
                return name
    return None


def featurize(msg, cues):
    """Input vector: one slot per cue word (present or not, chosen by counting, not learned), '?' flag, length.
    The same code runs in the page."""
    ws = set(WORD.findall(msg.lower()))
    x = np.zeros(len(cues) + 2)
    for i, c in enumerate(cues):
        x[i] = 1.0 if c in ws else 0.0
    x[-2] = 1.0 if msg.strip().endswith("?") else 0.0
    x[-1] = min(len(ws), 30) / 10
    return x


def profile_groups(data, n_groups, min_count=5, seed=0, names=None):
    """Word groups by counting: each word's profile is how much each reply intent becomes more or less likely after
    a message containing it; k-means groups words with similar profiles. Not learned, so they cost no parameters."""
    names = names or NAMES
    K = len(names)
    cnt = collections.Counter(w for m, _ in data for w in set(WORD.findall(m.lower())))
    vocab = sorted(w for w, c in cnt.items() if c >= min_count)  # sorted: the same groups on every run
    vid = {w: i for i, w in enumerate(vocab)}
    M, prior = np.zeros((len(vocab), K)), np.zeros(K)
    for m, l in data:
        k = names.index(l); prior[k] += 1
        for w in set(WORD.findall(m.lower())):
            if w in vid: M[vid[w], k] += 1
    prior = np.maximum(prior / prior.sum(), 1e-6)  # an intent absent from small data must not divide by zero
    M = np.log((M + 5 * prior) / (M.sum(1, keepdims=True) + 5) / prior)
    rng = np.random.default_rng(seed)
    C = M[rng.choice(len(M), n_groups, replace=False)]
    for _ in range(40):
        a = ((M[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        for g in range(n_groups):
            if (a == g).any(): C[g] = M[a == g].mean(0)
    return {w: int(a[vid[w]]) for w in vocab}


def featurize_groups(msg, groups, n_groups, cues):
    """Input vector: how many message words fall in each group (capped), cue words present, '?' flag, length.
    The same code runs in the page."""
    ws = set(WORD.findall(msg.lower()))
    x = np.zeros(n_groups + len(cues) + 2)
    for w in ws:
        if w in groups: x[groups[w]] += 1
    x[:n_groups] = np.minimum(x[:n_groups], 3) / 2
    for i, c in enumerate(cues):
        x[n_groups + i] = 1.0 if c in ws else 0.0
    x[-2] = 1.0 if msg.strip().endswith("?") else 0.0
    x[-1] = min(len(ws), 30) / 10
    return x


def pick_cues(data, n, names=None, min_df=30):
    """The n message words that tell the most about the reply's intent (mutual information), found by counting."""
    names = names or NAMES
    K, N = len(names), len(data)
    py = collections.Counter(l for _, l in data)
    df, joint = collections.Counter(), collections.Counter()
    for m, l in data:
        for w in set(WORD.findall(m.lower())):
            df[w] += 1; joint[w, l] += 1
    def mi(w):
        s = 0.0
        for l in names:
            for present in (1, 0):
                c = joint[w, l] if present else py[l] - joint[w, l]
                pw = df[w] / N if present else 1 - df[w] / N
                if c > 0:
                    s += c / N * np.log((c / N) / (pw * py[l] / N))
        return s
    return sorted((w for w in sorted(df) if df[w] >= min_df), key=mi, reverse=True)[:n]


def train(X, y, K, epochs=60, lr=0.05, l2=1e-4, seed=0):
    cw = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1))  # balance classes: catch-alls must not win by default
    rng = np.random.default_rng(seed)
    W, b = np.zeros((X.shape[1], K)), np.zeros(K)
    mW, vW, mb, vb, t = 0 * W, 0 * W, 0 * b, 0 * b, 0
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // 256)):
            z = X[idx] @ W + b
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1
            p *= cw[y[idx]][:, None]
            gW, gb = X[idx].T @ p / len(idx) + l2 * W, p.mean(0)
            t += 1
            for g, m, v, P in ((gW, mW, vW, W), (gb, mb, vb, b)):
                m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
                P -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def train_mlp(X, y, K, H, epochs=80, lr=0.01, l2=1e-4, seed=0, balance=True):
    """inputs -> H tanh units -> K intents. The hidden units can combine inputs (how + much = a price question),
    which a single layer cannot. Class-balanced like train()."""
    rng = np.random.default_rng(seed)
    F = X.shape[1]
    P = {"W1": rng.normal(0, 1 / np.sqrt(F), (F, H)), "b1": np.zeros(H), "W2": rng.normal(0, 1 / np.sqrt(H), (H, K)), "b2": np.zeros(K)}
    m = {k: 0 * v for k, v in P.items()}; v = {k: 0 * x for k, x in P.items()}; t = 0
    cw = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1)) if balance else np.ones(K)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // 256)):
            h = np.tanh(X[idx] @ P["W1"] + P["b1"]); z = h @ P["W2"] + P["b2"]
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1; p *= cw[y[idx]][:, None]; p /= len(idx)
            dh = (p @ P["W2"].T) * (1 - h * h)
            g = {"W2": h.T @ p + l2 * P["W2"], "b2": p.sum(0), "W1": X[idx].T @ dh + l2 * P["W1"], "b1": dh.sum(0)}
            t += 1
            for k in P:
                m[k] = 0.9 * m[k] + 0.1 * g[k]; v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                P[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return P


def mlp_scores(P, X):
    return np.tanh(X @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]


def main():
    docs = open(sys.argv[1], encoding="utf-8").read().split("\x00")
    pairs = []
    for d in docs:
        lines = [l.split(": ", 1)[1] for l in d.split("\n") if ": " in l]
        pairs += list(zip(lines, lines[1:]))
    freq = collections.Counter(w for m, _ in pairs for w in WORD.findall(m.lower()))
    common_ranked = [w for w, _ in freq.most_common(3000)]
    common = set(common_ranked[:300])
    data = [(m, label(m, r, common)) for m, r in pairs]
    data = [(m, l) for m, l in data if l]
    counts = collections.Counter(l for _, l in data)
    print(f"{len(pairs):,} message/reply pairs, {len(data):,} labelled ({len(data) / len(pairs):.0%})")
    print("  " + ", ".join(f"{n} {counts[n]}" for n in NAMES))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(data))
    cut = int(len(data) * 0.9)
    y_all = np.array([NAMES.index(l) for _, l in data])
    K = len(NAMES)
    majority = np.bincount(y_all[order[:cut]], minlength=K).argmax()
    te = order[cut:]
    print(f"\nheld-out {len(te):,} pairs; always answering the most common intent ({NAMES[majority]}) is right "
          f"{(y_all[te] == majority).mean():.1%}\n")
    best = None
    tr_data = [data[i] for i in order[:cut]]
    for n_cues in (3, 8, 20, 33, 110, 360):
        cues = pick_cues(tr_data, n_cues)
        X = np.stack([featurize(m, cues) for m, _ in data])
        W, b = train(X[order[:cut]], y_all[order[:cut]], K)
        pred = (X[te] @ W + b)
        top1 = (pred.argmax(1) == y_all[te]).mean()
        top3 = (np.argsort(-pred, 1)[:, :3] == y_all[te][:, None]).any(1).mean()
        bal = np.mean([(pred.argmax(1)[y_all[te] == k] == k).mean() for k in range(K) if (y_all[te] == k).any()])
        params = W.size + b.size
        print(f"  {params:6,} params ({n_cues:3d} cue words): top-1 {top1:.1%}, top-3 {top3:.1%}, per-intent average {bal:.1%}")
        if n_cues == 33:
            best = (cues, W, b, params, top1, top3, bal)
    cues, W, b, params, top1, top3, bal = best
    print("\nword groups (counted reply profiles) + cue words:")
    for n_groups, n_cues in ((17, 16), (108, 0)):
        groups, gcues = profile_groups(tr_data, n_groups), pick_cues(tr_data, n_cues)
        X = np.stack([featurize_groups(m, groups, n_groups, gcues) for m, _ in data])
        Wg, bg = train(X[order[:cut]], y_all[order[:cut]], K)
        pred = X[te] @ Wg + bg
        g1 = (pred.argmax(1) == y_all[te]).mean()
        g3 = (np.argsort(-pred, 1)[:, :3] == y_all[te][:, None]).any(1).mean()
        gb = np.mean([(pred.argmax(1)[y_all[te] == k] == k).mean() for k in range(K) if (y_all[te] == k).any()])
        print(f"  {Wg.size + bg.size:6,} params ({n_groups} groups + {n_cues} cue words): top-1 {g1:.1%}, top-3 {g3:.1%}, per-intent average {gb:.1%}")
        if n_groups == 17:  # the shipped model: same 972-parameter budget as 33 cue words, better on every measure
            cues, W, b, params, top1, top3, bal = gcues, Wg, bg, Wg.size + bg.size, g1, g3, gb
            ship_groups, ship_n = groups, n_groups
    print("  cue words of the 1K model:", " ".join(cues))
    print("\nwith a hidden layer (can combine inputs):")
    ship_mlp = None
    for n_groups, n_cues, H in ((17, 16, 15), (33, 16, 12), (17, 16, 48)):
        groups, gcues = profile_groups(tr_data, n_groups), pick_cues(tr_data, n_cues)
        X = np.stack([featurize_groups(m, groups, n_groups, gcues) for m, _ in data])
        P = train_mlp(X[order[:cut]], y_all[order[:cut]], K, H)
        pred = mlp_scores(P, X[te])
        n_par = sum(x.size for x in P.values())
        g1 = (pred.argmax(1) == y_all[te]).mean()
        g3 = (np.argsort(-pred, 1)[:, :3] == y_all[te][:, None]).any(1).mean()
        gb = np.mean([(pred.argmax(1)[y_all[te] == k] == k).mean() for k in range(K) if (y_all[te] == k).any()])
        print(f"  {n_par:6,} params ({n_groups} groups + {n_cues} cues -> {H} hidden): top-1 {g1:.1%}, top-3 {g3:.1%}, per-intent average {gb:.1%}")
        if n_par <= 1000 and (ship_mlp is None or gb > ship_mlp[-1]):
            ship_mlp = (groups, gcues, n_groups, P, n_par, g1, g3, gb)
    if ship_mlp[-1] > bal:  # ship the hidden-layer model if it beats the single layer at the same budget
        ship_groups, cues, ship_n, P, params, top1, top3, bal = ship_mlp
        hidden = {"W1": np.round(P["W1"], 5).tolist(), "b1": np.round(P["b1"], 5).tolist()}
        W, b = P["W2"], P["b2"]
    else:
        hidden = None
    out = {"intents": [{"name": n, "template": t} for n, _, t in INTENTS], "cues": cues, "groups": ship_groups, "n_groups": ship_n, "hidden": hidden,
           "W": np.round(W, 5).tolist(), "b": np.round(b, 5).tolist(), "params": params,
           "eval": {"top1": round(top1, 4), "top3": round(top3, 4), "balanced": round(float(bal), 4),
                    "majority": round(float((y_all[te] == majority).mean()), 4), "chance_balanced": round(1 / K, 4)},
           "common": common_ranked}
    json.dump(out, open(os.path.join(HERE, "templates.json"), "w"), separators=(",", ":"))
    print(f"\nwrote chat/templates.json: the {params:,}-parameter chooser")


if __name__ == "__main__":
    main()
