#!/usr/bin/env python3
"""Does custom data help Coda 0 Chat's template chooser? Compare training on DailyDialog only, DailyDialog + custom
conversations, and custom only, on two tests:
  real    the held-out DailyDialog pairs that chat/templates.py uses (real people, tidy English)
  casual  15% of the custom conversations, held out from every agent's file (texting style, written by an LLM)
Each setting is trained with 3 seeds; the spread shows what is noise.

Custom files: conversations separated by a blank line, lines "A: ..." / "B: ...".
  python3 -I chat/train_custom.py chat_docs.txt 'haiku/*.txt'
"""
import collections, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import templates as T  # noqa: E402
from train_big import pairs_of  # noqa: E402

PROBES = ["hey whats up", "Hi, how are you?", "thanks so much!!", "What do you do for work?",
          "wanna grab dinner tonight?", "i lost my job today", "I got the job!", "how much was it",
          "see ya tomorrow", "my laptop died again ugh", "lol same", "can you help me with something"]


def read_custom(pattern):
    convs = []
    for path in sorted(glob.glob(pattern)):
        agent = os.path.basename(path).split("_")[0]
        for block in open(path, encoding="utf-8").read().split("\n\n"):
            lines = [l.split(": ", 1)[1].strip() for l in block.strip().split("\n") if re.match(r"^[AB]: ", l)]
            if len(lines) >= 2:
                convs.append((agent, tuple(lines)))
    seen, out = set(), []
    for a, c in convs:  # drop exact duplicate conversations
        if c not in seen:
            seen.add(c); out.append((a, c))
    return out, len(convs)


def main():
    dd = pairs_of(sys.argv[1])
    freq = collections.Counter(w for m, _ in dd for w in T.WORD.findall(m.lower()))
    common = set(w for w, _ in freq.most_common(300))
    data = [(m, l) for m, r in dd if (l := T.label(m, r, common))]
    order = np.random.default_rng(0).permutation(len(data))
    cut = int(len(data) * 0.9)
    dd_train, real_test = [data[i] for i in order[:cut]], [data[i] for i in order[cut:]]

    convs, raw = read_custom(sys.argv[2])
    agents = sorted({a for a, _ in convs})
    rng = np.random.default_rng(0)
    held = {i for a in agents for i in (lambda idx: idx[: max(1, len(idx) * 15 // 100)])(
        [j for j in rng.permutation(len(convs)) if convs[j][0] == a])}
    def pairs(ids):
        return [(c[k], c[k + 1]) for i in ids for c in [convs[i][1]] for k in range(len(c) - 1)]
    c_tr_pairs, c_te_pairs = pairs(i for i in range(len(convs)) if i not in held), pairs(held)
    c_train = [(m, l) for m, r in c_tr_pairs if (l := T.label(m, r, common))]
    casual_test = [(m, l) for m, r in c_te_pairs if (l := T.label(m, r, common))]

    def describe(name, prs):
        ls = [T.label(m, r, common) for m, r in prs]
        c = collections.Counter(l for l in ls if l); n = sum(c.values())
        words = np.mean([len(r.split()) for _, r in prs])
        short = np.mean([len(r.split()) <= 4 for _, r in prs])
        print(f"  {name:22s} {len(prs):7,} pairs, replies {words:4.1f} words avg, {short:4.0%} short, "
              f"{n / len(prs):4.0%} match a template rule; top: " + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common(5)))
    print(f"custom data: {raw:,} conversations from {len(agents)} agents, {len(convs):,} after removing exact duplicates; "
          f"{len(convs) - len(held):,} train, {len(held):,} held out")
    describe("DailyDialog (people)", dd)
    describe("custom (agents)", c_tr_pairs + c_te_pairs)

    K = len(T.NAMES)
    tests = {"real": real_test, "casual": casual_test}
    ys = {k: np.array([T.NAMES.index(l) for _, l in v]) for k, v in tests.items()}

    def per_intent(pred, y):
        return np.mean([(pred[y == k] == k).mean() for k in range(K) if (y == k).any()])

    settings = {"DailyDialog only": dd_train, "DailyDialog + custom": dd_train + c_train, "custom only": c_train}
    results, probe_out = {}, {}
    for (n_groups, n_cues, H) in ((17, 16, 15), (108, 64, 64)):
        for name, train in settings.items():
            y = np.array([T.NAMES.index(l) for _, l in train])
            groups, cues = T.profile_groups(train, n_groups), T.pick_cues(train, n_cues)
            X = np.stack([T.featurize_groups(m, groups, n_groups, cues) for m, _ in train])
            Xt = {k: np.stack([T.featurize_groups(m, groups, n_groups, cues) for m, _ in v]) for k, v in tests.items()}
            scores = collections.defaultdict(list)
            for seed in range(3):
                P = T.train_mlp(X, y, K, H, seed=seed)
                for k in tests:
                    pred = T.mlp_scores(P, Xt[k])
                    scores[k, "intent"].append(per_intent(pred.argmax(1), ys[k]))
                    scores[k, "top3"].append((np.argsort(-pred, 1)[:, :3] == ys[k][:, None]).any(1).mean())
                if seed == 0 and n_groups == 17:
                    Xp = np.stack([T.featurize_groups(m, groups, n_groups, cues) for m in PROBES])
                    probe_out[name] = [T.NAMES[i] for i in T.mlp_scores(P, Xp).argmax(1)]
            n_par = sum(v.size for v in P.values())
            results[n_par, name] = scores
            fmt = lambda v: f"{np.mean(v):5.1%} ({min(v):.1%}-{max(v):.1%})"
            print(f"  {n_par:6,} params  {name:22s} real: per-intent {fmt(scores['real', 'intent'])} top-3 {np.mean(scores['real', 'top3']):.1%}"
                  f"   casual: per-intent {fmt(scores['casual', 'intent'])} top-3 {np.mean(scores['casual', 'top3']):.1%}", flush=True)

    tmpl = {n: t for n, _, t in T.INTENTS}
    print("\nwhat the 972-parameter model answers (seed 0):")
    for i, msg in enumerate(PROBES):
        print(f"  {msg!r:34s}")
        for name in ("DailyDialog only", "DailyDialog + custom"):
            print(f"      {name:22s} -> {tmpl[probe_out[name][i]]}")


if __name__ == "__main__":
    main()
