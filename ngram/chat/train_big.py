#!/usr/bin/env python3
"""Train Coda 0 Chat's template chooser on DailyDialog plus a large extra corpus (SODA: 1.16M conversations).

The test set is exactly the one chat/templates.py uses (the same held-out DailyDialog pairs, same seed), so scores
compare directly with the DailyDialog-only model. Trains each model size on: DailyDialog only, + 10% of the extra
corpus, + all of it. Writes chat/templates.json only if the 1K model improves on the same test.

  python3 -I chat/train_big.py chat_docs.txt soda_docs.txt
"""
import collections, json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import templates as T  # noqa: E402

COMMON = None


def pairs_of(path):
    out = []
    for d in open(path, encoding="utf-8").read().split("\x00"):
        lines = [l.split(": ", 1)[1] for l in d.split("\n") if ": " in l]
        out += list(zip(lines, lines[1:]))
    return out


def _label(chunk):
    return [T.label(m, r, COMMON) for m, r in chunk]


def _feat(args):
    msgs, groups, n_groups, cues = args
    return np.stack([T.featurize_groups(m, groups, n_groups, cues) for m in msgs]).astype(np.float32)


def chunks(xs, n=20000):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def main():
    global COMMON
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    dd = pairs_of(sys.argv[1])
    freq = collections.Counter(w for m, _ in dd for w in T.WORD.findall(m.lower()))
    common_ranked = [w for w, _ in freq.most_common(3000)]
    COMMON = set(common_ranked[:300])
    # DailyDialog exactly as templates.py: same labels, same shuffled 90/10 split, same test pairs
    data = [(m, l) for (m, _), l in zip(dd, _label(dd)) if l]
    order = np.random.default_rng(0).permutation(len(data))
    cut = int(len(data) * 0.9)
    dd_train, test = [data[i] for i in order[:cut]], [data[i] for i in order[cut:]]
    extra_pairs = pairs_of(sys.argv[2])
    log(f"DailyDialog: {len(dd_train):,} training pairs, {len(test):,} test pairs; extra corpus: {len(extra_pairs):,} pairs")
    with Pool() as pool:
        labels = [l for part in pool.map(_label, chunks(extra_pairs)) for l in part]
    extra = [(m, l) for (m, _), l in zip(extra_pairs, labels) if l]
    del extra_pairs, labels
    log(f"extra corpus: {len(extra):,} labelled pairs ({len(extra) / max(1, len(dd_train)):.0f}x DailyDialog's training pairs)")
    rng = np.random.default_rng(1)
    extra = [extra[i] for i in rng.permutation(len(extra))]
    K = len(T.NAMES)
    yt = np.array([T.NAMES.index(l) for _, l in test])

    def score(P, Xt):
        pred = T.mlp_scores(P, Xt)
        bal = np.mean([(pred.argmax(1)[yt == k] == k).mean() for k in range(K) if (yt == k).any()])
        top3 = (np.argsort(-pred, 1)[:, :3] == yt[:, None]).any(1).mean()
        return float(bal), float(top3), float((pred.argmax(1) == yt).mean())

    sizes = (("DailyDialog only", 0), ("+ 10% of the extra corpus", len(extra) // 10), ("+ all of it", len(extra)))
    models = ((17, 16, 15), (17, 16, 48), (108, 64, 64))
    results, best = {}, None
    for name, n_extra in sizes:
        train = dd_train + extra[:n_extra]
        y = np.array([T.NAMES.index(l) for _, l in train])
        min_count = 5 if n_extra == 0 else 50  # keep the word list the page downloads a reasonable size
        for n_groups, n_cues, H in models:
            groups, cues = T.profile_groups(train, n_groups, min_count), T.pick_cues(train, n_cues)
            with Pool() as pool:
                X = np.concatenate(pool.map(_feat, [(c, groups, n_groups, cues) for c in chunks([m for m, _ in train])]))
            Xt = _feat(([m for m, _ in test], groups, n_groups, cues))
            epochs = max(2, round(80 * 40000 / len(train)))  # about the same number of updates or more for big data
            P = T.train_mlp(X, y, K, H, epochs=epochs)
            n_par = sum(v.size for v in P.values())
            bal, top3, top1 = score(P, Xt)
            results[name, n_par] = bal
            log(f"{name:28s} {len(train):>10,} pairs  {n_par:6,} params: per-intent {bal:.1%}  top-3 {top3:.1%}")
            if n_par <= 1000 and (best is None or bal > best[0]):
                best = (bal, top3, top1, groups, n_groups, cues, P, n_par, name)
            del X
    print("\nper-intent accuracy on the same held-out DailyDialog test (27 intents, chance 3.7%):")
    print(f"  {'':28s}" + "".join(f"{p:>12,}" for p in sorted({k[1] for k in results})) + "  params")
    for name, _ in sizes:
        print(f"  {name:28s}" + "".join(f"{results[name, p]:12.1%}" for p in sorted({k[1] for k in results})))
    live = json.load(open(os.path.join(HERE, "templates.json")))
    bal, top3, top1, groups, n_groups, cues, P, n_par, name = best
    print(f"\nlive page model: per-intent {live['eval']['balanced']:.1%}; best 1K model here: {bal:.1%} ({name})")
    if bal > live["eval"]["balanced"] + 0.002:
        rnd = lambda a: np.round(a, 5).tolist()
        live.update({"cues": cues, "groups": groups, "n_groups": n_groups, "params": n_par,
                     "hidden": {"W1": rnd(P["W1"]), "b1": rnd(P["b1"])}, "W": rnd(P["W2"]), "b": rnd(P["b2"]),
                     "trained_on": name})
        live["eval"].update({"top1": round(top1, 4), "top3": round(top3, 4), "balanced": round(bal, 4)})
        json.dump(live, open(os.path.join(HERE, "templates.json"), "w"), separators=(",", ":"))
        log("wrote chat/templates.json")
    else:
        log("not better than the live model: templates.json left unchanged")


if __name__ == "__main__":
    main()
