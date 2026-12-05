#!/usr/bin/env python3
"""Build web/corpus.txt for the in-browser predictor.

The corpus is Python standard library source (PSF License), files in shuffled order, each preceded by a NUL
byte as in ngram.py. Test suites and site-packages are left out.

  python3 -I web/build_corpus.py --max-bytes 2000000
"""
import argparse, os, random, sysconfig

SKIP_DIRS = {"site-packages", "dist-packages", "test", "tests", "idle_test", "__pycache__"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdlib", default=sysconfig.get_paths()["stdlib"])
    ap.add_argument("--max-bytes", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus.txt"))
    a = ap.parse_args()

    paths = []
    for root, dirs, files in os.walk(a.stdlib):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        paths += [os.path.join(root, f) for f in sorted(files) if f.endswith(".py")]
    random.Random(a.seed).shuffle(paths)

    out, used = bytearray(), 0
    for path in paths:
        with open(path, "rb") as f:
            data = f.read().replace(b"\x00", b"")
        if len(out) + 1 + len(data) > a.max_bytes:
            continue  # skip a file that does not fit; a smaller one later may
        out += b"\x00" + data
        used += 1
    with open(a.out, "wb") as f:
        f.write(out)
    print(f"wrote {a.out}: {len(out):,} bytes from {used} of {len(paths)} files")


if __name__ == "__main__":
    main()
