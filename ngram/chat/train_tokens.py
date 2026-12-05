#!/usr/bin/env python3
"""Token-level Coda 0 for chat: train a BPE tokenizer on the dialogues and write the token stream.

Like an LLM, the page then predicts the next *token* (a word or word piece), not the next character.
Outputs chat/tokens.json (vocabulary + merges, which the page uses to tokenize what you type)
and chat/tokens.bin (the training dialogues as little-endian uint16 token ids, id 0 = start of dialogue).

  python3 -I chat/train_tokens.py chat_docs.txt
"""
import json, os, re, sys, unicodedata
import numpy as np
from tokenizers import Tokenizer, models, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = 4096
TEST_BYTES = 200_000
SPLIT = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\n| +")
FIX = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."}


def ascii_text(s):
    s = "".join(FIX.get(c, c) for c in s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^\n -~]", "", s)


def encoder(merges):
    rank = {tuple(m): i for i, m in enumerate(merges)}
    cache = {}

    def word(w):
        if w in cache:
            return cache[w]
        parts = list(w)
        while len(parts) > 1:
            best = min(range(len(parts) - 1), key=lambda i: rank.get((parts[i], parts[i + 1]), 1 << 30))
            if (parts[best], parts[best + 1]) not in rank:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        cache[w] = parts
        return parts
    return word


def main():
    docs = [ascii_text(d) for d in open(sys.argv[1], encoding="utf-8").read().split("\x00")]
    n, cut = 0, len(docs)
    while n < TEST_BYTES:
        cut -= 1; n += len(docs[cut])
    train, test = docs[:cut], docs[cut:]
    words = [w for d in train for w in SPLIT.findall(d)]
    alphabet = [chr(c) for c in range(32, 127)] + ["\n"]
    tok = Tokenizer(models.BPE())
    tok.train_from_iterator(words, trainers.BpeTrainer(vocab_size=VOCAB, initial_alphabet=alphabet,
                                                       special_tokens=["<doc>"], show_progress=False))
    model = json.loads(tok.to_str())["model"]
    merges = [m if isinstance(m, list) else m.split(" ", 1) for m in model["merges"]]
    vocab = sorted(model["vocab"], key=model["vocab"].get)
    tid = {t: i for i, t in enumerate(vocab)}
    enc = encoder(merges)

    def ids(d):
        return [tid[p] for w in SPLIT.findall(d) for p in enc(w)]
    stream = []
    for d in train:
        stream.append(0); stream += ids(d)
    np.array(stream, dtype="<u2").tofile(os.path.join(HERE, "tokens.bin"))
    test_ids = [[0] + ids(d) for d in test]
    json.dump({"vocab": vocab, "merges": merges, "split": SPLIT.pattern,
               "test": {"ids": test_ids, "bytes": sum(len(d) for d in test)}},
              open(os.path.join(HERE, "tokens.json"), "w"), separators=(",", ":"))
    nb = sum(len(d) for d in train)
    print(f"{len(vocab)} tokens; train {len(stream):,} tokens from {nb / 1e6:.1f} MB ({nb / len(stream):.2f} bytes/token); "
          f"test {len(test)} dialogues")
    print("example:", [vocab[i] for i in ids("You: Hi, how are you doing today?\nCoda: ")])


if __name__ == "__main__":
    main()
