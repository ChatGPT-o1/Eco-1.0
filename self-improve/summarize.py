"""Turn a stream run's log.jsonl into the markdown tables used in the README.

  python summarize.py runs/main
"""

from __future__ import annotations

import json
import sys


def load(path):
    snaps, updates = [], []
    for line in open(path):
        r = json.loads(line)
        if "tag" in r:
            snaps.append(r)
        elif "family" in r and "update" in r:
            updates.append(r)
    return snaps, updates


def main(run):
    snaps, updates = load(f"{run}/log.jsonl")
    start, end = snaps[0], snaps[-1]
    trained = [s["tag"].split(":", 1)[1] for s in snaps[1:]]
    after = {f: s["acc_weights"][f] for f, s in zip(trained, snaps[1:])}
    watch = [f for f in start["acc_weights"] if f not in trained]
    pct = lambda x: f"{100 * x:.0f}"
    mem = end.get("acc_memory", {})
    print(f"Run `{run}`: {len(trained)} tasks learned one after another, {end['minutes']:.0f} min, "
          f"{end['cost'].get('attempts', 0)} attempts.\n")
    print("| task | before | right after learning it | at the end (weights only) | at the end (+ memory) |")
    print("|---|---|---|---|---|")
    for f in trained:
        print(f"| {f} | {pct(start['acc_weights'][f])} | {pct(after[f])} | {pct(end['acc_weights'][f])} | "
              f"{pct(mem[f]) if f in mem else '-'} |")
    n = len(trained)
    avg = lambda d, fs: sum(d[f] for f in fs) / max(len(fs), 1)
    print(f"| **mean of {n}** | **{pct(avg(start['acc_weights'], trained))}** | **{pct(avg(after, trained))}** | "
          f"**{pct(avg(end['acc_weights'], trained))}** | "
          f"**{pct(avg(mem, trained)) if mem else '-'}** |")
    if watch:
        print("\nNever practised (zero-shot transfer from the other tasks):\n")
        print("| task | before | at the end | at the end (+ memory) |")
        print("|---|---|---|---|")
        for f in watch:
            print(f"| {f} | {pct(start['acc_weights'][f])} | {pct(end['acc_weights'][f])} | "
                  f"{pct(mem[f]) if f in mem else '-'} |")
    print(f"\nGeneral ability (drift, extra nats per token on the base model's own everyday answers; 0 = unchanged): "
          + ", ".join(f"{s['tag']}: {s['drift']:+.3f}" for s in (snaps[0], snaps[len(snaps) // 2], snaps[-1])))
    forgot = [(f, after[f] - end["acc_weights"][f]) for f in trained]
    worst = sorted(forgot, key=lambda x: -x[1])[:5]
    print("Largest drops from right-after-learning to the end: " + ", ".join(f"{f} {-100 * d:+.0f}" for f, d in worst))
    print(f"Cost: {end['cost']}")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
