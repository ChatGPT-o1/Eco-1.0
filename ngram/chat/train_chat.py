#!/usr/bin/env python3
"""Coda 0 for conversation: write chat/corpus.txt and chat/gate.json from DailyDialog transcripts.

Input: dialogues as 'You: ...\\nCoda: ...' separated by NUL (made from DailyDialog, CC BY-NC-SA 4.0).
  python3 -I chat/train_chat.py chat_docs.txt
"""
import json, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ngram, coda0
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "web"))
from train_gate import r

coda0.MATCH_LENS = (12, 24)
docs = [d.encode() for d in open(sys.argv[1], encoding="utf-8").read().split("\x00")]
corpus_docs, gate_docs, test_docs, got, i = [], [], [], 0, 0
while got < 3_000_000: corpus_docs.append(docs[i]); got += len(docs[i]) + 1; i += 1
for bucket, n in ((gate_docs, 1_000_000), (test_docs, 200_000)):
    got = 0
    while got < n: bucket.append(docs[i]); got += len(docs[i]); i += 1
corpus = b"".join(b"\x00" + d for d in corpus_docs)
open(os.path.join(HERE, "corpus.txt"), "wb").write(corpus)
torch.manual_seed(0)
model = ngram.NGramModel(ngram.train(corpus, 6))
tables, code_tabs = coda0.build_match_tables(corpus, coda0.MATCH_LENS), coda0.build_code_tables(corpus)
tr, te = (coda0.features(model, tables, code_tabs, d) for d in (gate_docs, test_docs))
use = torch.ones(tr[0].shape[1], dtype=torch.bool)
bits, params, gate = coda0.train_gate(tr, te, use, 3)
plain = (-torch.log2(te[0][:, 6])).mean().item()
ck_text = test_docs[0][:1200]
ck = coda0.features(model, tables, code_tabs, [ck_text])
with torch.no_grad():
    ck_bits = gate(ck[2], ck[1], ck[0], use).sum().item()
json.dump({"order": 6, "cache_order": coda0.CACHE_ORDER, "match_lens": [12, 24], "ctx": coda0.CTX,
           "emb": r(gate.emb.weight), "hid_w": r(gate.hid.weight), "hid_b": r(gate.hid.bias),
           "out_w": r(gate.out.weight), "out_b": r(gate.out.bias), "params": params,
           "eval": {"coda_bits_per_byte": round(bits, 4), "plain_bits_per_byte": round(plain, 4)},
           "check": {"text": ck_text.decode(), "bits": ck_bits, "bytes": len(ck_text)}},
          open(os.path.join(HERE, "gate.json"), "w"), separators=(",", ":"))
print(f"corpus {len(corpus)/1e6:.1f} MB; unseen dialogues: Coda 0 {bits:.4f} bits/byte, plain 6-gram {plain:.4f}")
