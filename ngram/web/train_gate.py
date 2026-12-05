#!/usr/bin/env python3
"""Train Coda 0's gate for the browser page and write web/gate.json.

The page counts web/corpus.txt itself (global 6-gram, long matches of 12 and 24 bytes, three code-aware models).
The gate is trained here on standard-library files that are NOT in the corpus, and scored on further unseen files,
so gate.json also carries honest bits/byte figures for the page to show, plus a check text the page can score to
confirm its JavaScript port agrees with Python.

  python3 -I web/build_corpus.py && python3 -I web/train_gate.py
"""
import json, os, random, sys, sysconfig
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ngram, coda0

ORDER = 6
coda0.MATCH_LENS = (12, 24)
SKIP_DIRS = {"site-packages", "dist-packages", "test", "tests", "idle_test", "__pycache__"}


def unseen_files(corpus, seed=1):
    paths = []
    for root, dirs, files in os.walk(sysconfig.get_paths()["stdlib"]):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        paths += [os.path.join(root, f) for f in sorted(files) if f.endswith(".py")]
    random.Random(seed).shuffle(paths)
    for p in paths:
        with open(p, "rb") as f:
            data = f.read().replace(b"\x00", b"")
        if len(data) > 200 and b"\x00" + data not in corpus:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            yield data


def take(gen, n_bytes):
    out, got = [], 0
    for d in gen:
        out.append(d); got += len(d)
        if got >= n_bytes:
            break
    return out


def r(t):
    return [round(float(x), 6) for x in t] if t.dim() == 1 else [r(row) for row in t]


def main():
    torch.manual_seed(0)
    corpus = open(os.path.join(HERE, "corpus.txt"), "rb").read()
    model = ngram.NGramModel(ngram.train(corpus, ORDER))
    tables = coda0.build_match_tables(corpus, coda0.MATCH_LENS)
    code_tabs = coda0.build_code_tables(corpus)
    files = unseen_files(corpus)
    gate_docs, test_docs = take(files, 1_000_000), take(files, 200_000)
    tr = coda0.features(model, tables, code_tabs, gate_docs)
    te = coda0.features(model, tables, code_tabs, test_docs)
    use = torch.ones(tr[0].shape[1], dtype=torch.bool)
    bits, params, gate = coda0.train_gate(tr, te, use, 3)
    plain = (-torch.log2(te[0][:, ORDER])).mean().item()
    check_text = test_docs[0][:1200]
    ck = coda0.features(model, tables, code_tabs, [check_text])
    with torch.no_grad():
        check_bits = gate(ck[2], ck[1], ck[0], use).sum().item()
    out = {
        "order": ORDER, "cache_order": coda0.CACHE_ORDER, "match_lens": list(coda0.MATCH_LENS), "ctx": coda0.CTX,
        "components": ["order 0", *[f"order {k}" for k in range(1, ORDER + 1)], "cache", "match 12", "match 24",
                       "column", "word", "state"],
        "emb": r(gate.emb.weight), "hid_w": r(gate.hid.weight), "hid_b": r(gate.hid.bias),
        "out_w": r(gate.out.weight), "out_b": r(gate.out.bias), "params": params,
        "eval": {"files": len(test_docs), "bytes": len(te[0]), "coda_bits_per_byte": round(bits, 4),
                 "plain_bits_per_byte": round(plain, 4), "gate_bytes": len(tr[0])},
        "check": {"text": check_text.decode("utf-8"), "bits": check_bits, "bytes": len(check_text)},
    }
    with open(os.path.join(HERE, "gate.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"gate {params:,} params, trained on {len(tr[0]):,} bytes of unseen files")
    print(f"on {len(te[0]):,} further unseen bytes: Coda 0 {bits:.4f} bits/byte, plain 6-gram {plain:.4f}")
    print(f"wrote {os.path.join(HERE, 'gate.json')} ({os.path.getsize(os.path.join(HERE, 'gate.json')) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
