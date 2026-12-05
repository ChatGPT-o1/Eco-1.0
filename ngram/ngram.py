#!/usr/bin/env python3
"""Byte-level n-gram predictor with interpolated modified Kneser-Ney smoothing. No dependencies.

It predicts the next byte from the previous N-1 bytes, using counts only. Quality is reported as bits per
UTF-8 byte, the same metric as model-surgery/evaluate.py, so the numbers compare directly with the LLMs there.

Each document is preceded by a NUL byte, so the model also learns where documents start.

  python -I ngram.py train    --data msdata/count_code.jsonl --order 6 --max-bytes 8000000 --out runs/code6.pkl
  python -I ngram.py eval     --model runs/code6.pkl --data msdata/heldout_code.jsonl
  python -I ngram.py generate --model runs/code6.pkl --prompt "def fib(n):" --bytes 200 --temp 0.8

--data takes .jsonl files (field "text"), plain files, or directories (files ending in --ext).
The model file is a pickle: only load models you trained yourself.
"""
import argparse, json, math, os, pickle, random, sys, time
from collections import Counter

BOUNDARY = b"\x00"  # starts every document
ALPHABET = 256      # every byte is possible, so every probability is defined


def read_docs(paths, ext=".py", field="text"):
    """Yield each document as bytes."""
    for path in paths:
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                dirs.sort()
                for name in sorted(files):
                    if name.endswith(ext):
                        try:
                            with open(os.path.join(root, name), "rb") as f:
                                yield f.read()
                        except OSError:
                            pass
        elif path.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)[field].encode("utf-8")
        else:
            with open(path, "rb") as f:
                yield f.read()


def build_stream(paths, max_bytes, ext=".py", field="text"):
    """Join documents, each after a BOUNDARY, up to max_bytes. Returns (bytes, documents used)."""
    out, docs = bytearray(), 0
    for doc in read_docs(paths, ext, field):
        room = max_bytes - len(out) - len(BOUNDARY)
        if room <= 0:
            break
        out += BOUNDARY + doc[:room]
        docs += 1
    return bytes(out), docs


# ---------------------------------------------------------------- training

def count_ngrams(text, k):
    """Raw count of every k-byte window in text."""
    return Counter(text[i:i + k] for i in range(len(text) - k + 1))


def modified_kn_discounts(table):
    """Chen & Goodman discounts (D1, D2, D3+) estimated from the count-of-counts of one table."""
    cc = Counter(table.values())
    n1, n2, n3, n4 = cc[1], cc[2], cc[3], cc[4]
    if min(n1, n2, n3, n4) == 0:
        return (0.5, 1.0, 1.5)  # too little data to estimate; use the usual defaults
    y = n1 / (n1 + 2 * n2)
    d = (1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3)
    # with few distinct n-grams (e.g. unigrams of English) the estimate can leave [0, c]: clamp it
    return tuple(min(max(x, 0.05), c - 0.05) for x, c in zip(d, (1, 2, 3)))


def context_stats(table, discounts):
    """Per context h: (total count of its continuations, gamma(h)), where gamma(h) is the probability
    mass taken from the observed continuations, (D1*N1 + D2*N2 + D3*N3+) / total, and handed to lower orders."""
    acc = {}
    for gram, c in table.items():
        h = gram[:-1]
        d = discounts[min(c, 3) - 1]
        e = acc.get(h)
        if e is None:
            acc[h] = [c, d]
        else:
            e[0] += c
            e[1] += d
    return {h: (total, mass / total) for h, (total, mass) in acc.items()}


def train(text, order):
    """Return the model state (a plain dict) for an order-N interpolated modified Kneser-Ney model."""
    tables = [None] * (order + 1)
    tables[order] = count_ngrams(text, order)
    for k in range(order - 1, 0, -1):
        # Lower orders use continuation counts: how many distinct bytes precede each k-gram.
        raw_higher = tables[order] if k + 1 == order else count_ngrams(text, k + 1)
        cont = Counter()
        for gram in raw_higher:
            cont[gram[1:]] += 1
        tables[k] = cont
    discounts = [None] + [modified_kn_discounts(tables[k]) for k in range(1, order + 1)]
    ctx = [None] + [context_stats(tables[k], discounts[k]) for k in range(1, order + 1)]
    return {"order": order, "counts": tables, "discounts": discounts, "ctx": ctx}


# ---------------------------------------------------------------- inference

class NGramModel:
    def __init__(self, state):
        self.order = state["order"]
        self.counts = state["counts"]
        self.discounts = state["discounts"]
        self.ctx = state["ctx"]

    def prob(self, hist, byte):
        """P(byte | hist). hist is the last order-1 bytes of the document (padded with BOUNDARY at its start)."""
        p = 1.0 / ALPHABET
        for k in range(1, self.order + 1):
            h = hist[len(hist) - (k - 1):]  # the last k-1 bytes; empty for k=1
            entry = self.ctx[k].get(h)
            if entry is None:
                continue  # this context never occurred: back off without changing p
            total, gamma = entry
            c = self.counts[k].get(h + bytes((byte,)), 0)
            discounted = (c - self.discounts[k][min(c, 3) - 1]) if c else 0.0
            p = discounted / total + gamma * p
        return p

    def distribution(self, hist):
        """P(. | hist) over all 256 byte values; sums to 1."""
        probs = [1.0 / ALPHABET] * ALPHABET
        for k in range(1, self.order + 1):
            h = hist[len(hist) - (k - 1):]
            entry = self.ctx[k].get(h)
            if entry is None:
                continue
            total, gamma = entry
            counts, disc = self.counts[k], self.discounts[k]
            for byte in range(ALPHABET):
                c = counts.get(h + bytes((byte,)), 0)
                discounted = (c - disc[min(c, 3) - 1]) / total if c else 0.0
                probs[byte] = discounted + gamma * probs[byte]
        return probs

    def score(self, doc):
        """Return (total bits, bytes) for one document, scored from a fresh BOUNDARY-padded history."""
        hist = BOUNDARY * (self.order - 1)
        bits = 0.0
        for byte in doc:
            bits -= math.log2(self.prob(hist, byte))
            if self.order > 1:
                hist = hist[1:] + bytes((byte,))
        return bits, len(doc)

    def generate(self, prompt, n_bytes, temp=0.0, seed=0):
        """Continue prompt by up to n_bytes. temp 0 is greedy; stops at a document boundary."""
        rng = random.Random(seed)
        hist = ((BOUNDARY * (self.order - 1)) + prompt)[-(self.order - 1):] if self.order > 1 else b""
        out = bytearray()
        for _ in range(n_bytes):
            probs = self.distribution(hist)
            if temp <= 0:
                byte = max(range(ALPHABET), key=probs.__getitem__)
            else:
                logs = [math.log(p) for p in probs]
                top = max(logs)
                weights = [math.exp((x - top) / temp) for x in logs]  # log space: no underflow
                byte = rng.choices(range(ALPHABET), weights=weights)[0]
            if byte == 0:
                break
            out.append(byte)
            if self.order > 1:
                hist = hist[1:] + bytes((byte,))
        return bytes(out)


def save(state, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with open(path, "rb") as f:
        return NGramModel(pickle.load(f))


# ---------------------------------------------------------------- command line

def cmd_train(a):
    t0 = time.time()
    text, docs = build_stream(a.data, a.max_bytes, a.ext, a.field)
    print(f"training on {len(text):,} bytes from {docs:,} documents (order {a.order})", flush=True)
    state = train(text, a.order)
    for k in range(1, a.order + 1):
        print(f"  order {k}: {len(state['counts'][k]):,} distinct n-grams, "
              f"discounts {tuple(round(d, 3) for d in state['discounts'][k])}")
    save(state, a.out)
    print(f"saved {a.out} in {time.time() - t0:.0f}s")


def cmd_eval(a):
    model = load(a.model)
    bits, nbytes, ndocs, t0 = 0.0, 0, 0, time.time()
    for doc in read_docs(a.data, a.ext, a.field):
        if a.max_docs and ndocs >= a.max_docs:
            break
        b, n = model.score(doc)
        bits, nbytes, ndocs = bits + b, nbytes + n, ndocs + 1
    if nbytes == 0:
        sys.exit("no documents to score")
    print(json.dumps({"order": model.order, "bits_per_byte": round(bits / nbytes, 4),
                      "documents": ndocs, "bytes": nbytes, "seconds": round(time.time() - t0, 1)}))


def cmd_generate(a):
    model = load(a.model)
    prompt = a.prompt.encode("utf-8")
    out = model.generate(prompt, a.bytes, a.temp, a.seed)
    print((prompt + out).decode("utf-8", errors="replace"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="count n-grams and save a model")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--ext", default=".py", help="file extension when --data is a directory")
    t.add_argument("--field", default="text", help="JSON field when --data is a .jsonl file")
    t.add_argument("--order", type=int, default=6, help="context length in bytes + 1")
    t.add_argument("--max-bytes", type=int, default=8_000_000, help="training-text cap")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="bits per UTF-8 byte on held-out documents")
    e.add_argument("--model", required=True)
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--ext", default=".py")
    e.add_argument("--field", default="text")
    e.add_argument("--max-docs", type=int, default=0, help="0 = all")
    e.set_defaults(fn=cmd_eval)

    g = sub.add_parser("generate", help="continue a prompt")
    g.add_argument("--model", required=True)
    g.add_argument("--prompt", default="")
    g.add_argument("--bytes", type=int, default=200)
    g.add_argument("--temp", type=float, default=0.0, help="0 = greedy")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=cmd_generate)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
