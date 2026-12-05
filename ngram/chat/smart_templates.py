#!/usr/bin/env python3
"""Smarter templates: copy slots. Words a reply repeats from what was just said become a slot ({copy}), filled at
reply time from the message, so a template can carry the conversation's own content.

  "Do you like spending time with people?" -> "Yes, I love spending time with people."
  template: "Yes, I love {copy}."   (the slot is filled with words of the message)

Measures coverage of held-out replies, same corpora, split and grouping as chat/scale_templates.py and
chat/combine_templates.py, for: plain whole templates, smart whole templates, plain parts (up to 3 sentences), smart
parts. Copy sources: the message only, or the whole conversation so far. A word counts as copied if it is a content
word (not among the 150 most common words) found in the source, or a common word between two copied words.
Coverage here assumes the slot is filled with the right words; the chooser's job of picking them is not scored.

  python3 -I chat/smart_templates.py dailydialog chat_docs.txt [soda10k soda_docs.txt 10000]
"""
import collections, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_templates import Grouper, load, key, WORD, SEED, log  # noqa: E402
from combine_templates import sentences  # noqa: E402

T_GRID = (30, 300, 3000, 10000)
SLOT = "xcopyx"


def abstract(text, source, common):
    """The reply's words, with the words it repeats from source as one slot per run."""
    toks = WORD.findall(re.sub(r"\d+", "#", text.lower()))
    have = set(WORD.findall(re.sub(r"\d+", "#", source.lower())))
    content = [t in have and t not in common and t != "#" and len(t) > 1 for t in toks]
    copied = list(content)
    idx = [i for i, c in enumerate(content) if c]
    for a, b in zip(idx, idx[1:]):  # common words between two copied words, also in the source: part of the run
        if all(toks[j] in have for j in range(a + 1, b)):
            for j in range(a + 1, b):
                copied[j] = True
    out = []
    for t, c in zip(toks, copied):
        if c:
            if not out or out[-1] != SLOT:
                out.append(SLOT)
        else:
            out.append(t)
    return " ".join(out), sum(content), len(toks)


def coverage(train_units, test_units, T_grid):
    """train_units / test_units: lists of lists of abstract strings (one list per reply: its whole form or its parts).
    A test reply is covered at T if every unit's nearest group ranks below T."""
    keys = collections.Counter(u for us in train_units for u in us)
    g = Grouper(keys); g.cluster(keys)
    flat = [u for us in test_units for u in us]
    rk = g.ranks(flat)
    worst, i = [], 0
    for us in test_units:
        r = rk[i:i + len(us)]; i += len(us)
        worst.append(r.max() if len(r) and (r >= 0).all() else 10 ** 9)
    worst = np.array(worst)
    return {T: float((worst < T).mean()) for T in T_grid}, g


def run(name, convs):
    rng = np.random.default_rng(SEED)
    held = set(rng.permutation(len(convs))[: len(convs) // 10])
    def triples(ids):
        return [(" ".join(c[:k + 1]), c[k], c[k + 1]) for i, c in enumerate(convs) if i in ids for k in range(len(c) - 1)]
    tr = triples(set(range(len(convs))) - held)
    te = triples(held)
    common = {w for w, _ in collections.Counter(w for _, _, r in tr for w in WORD.findall(r.lower())).most_common(150)}
    log(f"{name}: {len(tr):,} training replies, {len(te):,} held out")
    copied = collections.Counter()
    for src, s in (("message", 1), ("conversation", 0)):
        for h, m, r in te:
            _, c, n = abstract(r, m if s else h, common)
            copied[src, "content"] += c; copied[src, "all"] += n
            copied[src, "replies"] += c > 0
    for src in ("message", "conversation"):
        print(f"  content words of held-out replies repeated from the {src}: {copied[src, 'content'] / copied[src, 'all']:.1%} "
              f"of all reply words; {copied[src, 'replies'] / len(te):.0%} of replies repeat at least one")

    rows = {}
    for label, src_of in (("plain", None), ("smart, copy from the message", lambda h, m: m),
                          ("smart, copy from the conversation", lambda h, m: h)):
        def units(data, parts, test):
            out = []
            for h, m, r in data:
                pieces = sentences(r) if parts else [r]
                if parts and test and len(pieces) > 3:
                    out.append([]); continue  # needs more than 3 slots (as in combine_templates.py): not producible
                out.append([abstract(p, src_of(h, m), common)[0] if src_of else key(p) for p in pieces])
            return out
        for parts in (False, True):
            cov, g = coverage(units(tr, parts, False), units(te, parts, True), T_grid=T_GRID)
            rows[label, parts] = cov
            log(f"{name}: {label:34s} {'parts (up to 3)' if parts else 'whole replies':16s} " +
                "  ".join(f"{T:,}: {cov[T]:5.1%}" for T in T_GRID))
            if label.startswith("smart, copy from the message") and parts:
                print("      largest smart parts:", " | ".join(g.example[r].replace(SLOT, "{copy}") for r in range(12)))
    print(f"\n  {name}: share of held-out replies that can be produced")
    print(f"    {'':44s}" + "".join(f"{T:>10,}" for T in T_GRID))
    for (label, parts), cov in rows.items():
        print(f"    {label + (', parts' if parts else ', whole'):44s}" + "".join(f"{cov[T]:10.1%}" for T in T_GRID))


def main():
    a = sys.argv[1:]
    while a:
        name, path = a[0], a[1]
        max_docs = int(a[2]) if len(a) > 2 and a[2].isdigit() else None
        a = a[3:] if max_docs else a[2:]
        run(name, load(path, max_docs))
        print()


if __name__ == "__main__":
    main()
