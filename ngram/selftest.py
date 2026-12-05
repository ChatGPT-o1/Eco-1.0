#!/usr/bin/env python3
"""Mechanics checks for ngram.py. Needs no data and runs in a few seconds.

  python -I selftest.py
"""
import os, pickle, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    return ok


def model_for(text, order):
    return ngram.NGramModel(ngram.train(text, order))


def main():
    rng = random.Random(0)
    code = ("def add(a, b):\n    return a + b\n\nfor i in range(10):\n    print(add(i, i))\n" * 40).encode()
    prose = b"hello world, this is a small test document.\n" * 60
    noise = bytes(rng.randrange(1, 256) for _ in range(3000))
    train_text = b"".join(ngram.BOUNDARY + d for d in (code, prose, noise))
    held = b"\x00" + b"def mul(x, y):\n    return x * y\n\nfor j in range(5):\n    print(mul(j, 2))\n" * 5

    results = []
    for order in (1, 2, 3, 5):
        m = model_for(train_text, order)
        worst, floor = 0.0, 1.0
        for _ in range(200):
            i = rng.randrange(len(train_text) - order)
            hist = train_text[i:i + order - 1]
            probs = m.distribution(hist)
            worst = max(worst, abs(sum(probs) - 1))
            floor = min(floor, min(probs))
        results.append(check(f"order {order}: distribution sums to 1", worst < 1e-9, f"max error {worst:.1e}"))
        results.append(check(f"order {order}: every byte has positive probability", floor > 0, f"min {floor:.1e}"))

        probs = m.distribution(hist)
        agree = all(abs(m.prob(hist, b) - probs[b]) < 1e-12 for b in range(0, 256, 7))
        results.append(check(f"order {order}: prob() agrees with distribution()", agree))

    m4 = model_for(train_text, 4)
    bits, n = m4.score(b"\x00" + b"abcd" * 50)
    m_rep = model_for(b"\x00" + b"abcd" * 500, 4)
    bits, n = m_rep.score(b"\x00" + b"abcd" * 50)
    results.append(check("repetitive text is cheap", bits / n < 0.1, f"{bits / n:.3f} bits/byte"))

    b1 = model_for(train_text, 1).score(held)
    b4 = m4.score(held)
    results.append(check("order 4 beats order 1 on held-out code",
                         b4[0] / b4[1] < b1[0] / b1[1],
                         f"order1 {b1[0] / b1[1]:.3f}, order4 {b4[0] / b4[1]:.3f} bits/byte"))

    state = ngram.train(train_text, 3)
    a = ngram.NGramModel(state)
    b = ngram.NGramModel(pickle.loads(pickle.dumps(state)))
    results.append(check("save/load round trip gives identical scores", a.score(held) == b.score(held)))

    g1 = m4.generate(b"def ", 60, temp=0)
    g2 = m4.generate(b"def ", 60, temp=0)
    g3 = m4.generate(b"def ", 60, temp=0.8, seed=1)
    results.append(check("greedy generation is deterministic", g1 == g2 and len(g1) <= 60, repr(g1[:40])))
    results.append(check("sampled generation runs", isinstance(g3, bytes) and len(g3) <= 60))

    print()
    print("all checks passed" if all(results) else "SOME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
