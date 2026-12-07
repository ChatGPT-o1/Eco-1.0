"""Download multi-turn chat data, train a BPE tokenizer and write token files for train.py.

Sources (Hugging Face, Apache-2.0):
  - HuggingFaceTB/everyday-conversations-llama3.1-2k : 2.2k short, simple multi-turn chats (oversampled)
  - HuggingFaceTB/smol-smoltalk                       : the SmolLM2 chat mix made for small models; we keep
                                                        the general-chat subsets (no code, no long documents)
Output in --out:
  tokenizer.json, train.bin / val.bin (uint16 token ids), train_mask.bin / val_mask.bin (uint8, 1 where the
  assistant wrote the token), meta.json

Example:
  python -I prepare_data.py --out data/ --shards 1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatformat import SPECIAL_TOKENS, ChatTokenizer  # noqa: E402

EVERYDAY = "HuggingFaceTB/everyday-conversations-llama3.1-2k"
SMOLTALK = "HuggingFaceTB/smol-smoltalk"
DEFAULT_SUBSETS = "smol-magpie-ultra-short,openhermes-50k,smol-contraints,explore-instruct-rewrite"


def clean(messages) -> list[dict] | None:
    out = []
    for m in messages:
        role, content = m["role"], (m["content"] or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            return None
        out.append({"role": role, "content": content})
    if not any(m["role"] == "assistant" for m in out):
        return None
    return out


def load_conversations(args) -> tuple[list[list[dict]], list[list[dict]]]:
    train, val = [], []
    for split, dest, repeat in (("train_sft", train, args.everyday_repeat), ("test_sft", val, 1)):
        p = hf_hub_download(EVERYDAY, f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                            local_dir=args.cache)
        convs = [c for c in map(clean, pq.read_table(p, columns=["messages"]).column("messages").to_pylist()) if c]
        dest.extend(convs * repeat)
        print(f"{EVERYDAY} {split}: {len(convs)} conversations (x{repeat})")

    subsets = set(s for s in args.subsets.split(",") if s)
    for i in range(args.shards):
        p = hf_hub_download(SMOLTALK, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset",
                            local_dir=args.cache)
        t = pq.read_table(p, columns=["messages", "source"])
        kept = 0
        for msgs, src in zip(t.column("messages").to_pylist(), t.column("source").to_pylist()):
            if src in subsets and (c := clean(msgs)):
                train.append(c)
                kept += 1
        print(f"{SMOLTALK} shard {i}: kept {kept} conversations from {sorted(subsets)}")
    return train, val


def train_tokenizer(convs: list[list[dict]], vocab_size: int, max_chars: int, path: str):
    def texts():
        n = 0
        for c in convs:
            for m in c:
                yield m["content"]
                n += len(m["content"])
            if n > max_chars:
                return

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts(), trainer)
    tok.save(path)
    print(f"tokenizer: {tok.get_vocab_size()} tokens -> {path}")


def write_split(ct: ChatTokenizer, convs, max_tokens: int, prefix: str) -> dict:
    ids_all, mask_all, kept, dropped = [], [], 0, 0
    for c in convs:
        ids, mask = ct.encode_conversation(c)
        if len(ids) > max_tokens:
            dropped += 1
            continue
        ids_all.extend(ids)
        mask_all.extend(mask)
        kept += 1
    np.array(ids_all, dtype=np.uint16).tofile(prefix + ".bin")
    np.array(mask_all, dtype=np.uint8).tofile(prefix + "_mask.bin")
    info = dict(conversations=kept, dropped_too_long=dropped, tokens=len(ids_all),
                assistant_tokens=int(sum(mask_all)))
    print(f"{os.path.basename(prefix)}: {info}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--cache", default=None, help="download folder (default: <out>/download)")
    ap.add_argument("--shards", type=int, default=1, help="smol-smoltalk shards to use, 0-4 (~29k chats each kept)")
    ap.add_argument("--subsets", default=DEFAULT_SUBSETS, help="smol-smoltalk 'source' values to keep")
    ap.add_argument("--everyday-repeat", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tok-chars", type=int, default=40_000_000, help="characters used to train the tokenizer")
    ap.add_argument("--max-conv-tokens", type=int, default=2048, help="drop longer conversations")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--tokenizer", help="reuse this tokenizer.json instead of training a new one")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.vocab > 65535:
        ap.error("--vocab must fit in uint16")
    os.makedirs(args.out, exist_ok=True)
    args.cache = args.cache or os.path.join(args.out, "download")

    train, val = load_conversations(args)
    rng = random.Random(args.seed)
    rng.shuffle(train)
    n_val = int(len(train) * args.val_frac)
    val, train = val + train[:n_val], train[n_val:]

    tok_path = os.path.join(args.out, "tokenizer.json")
    if args.tokenizer:
        if os.path.abspath(args.tokenizer) != os.path.abspath(tok_path):
            shutil.copy(args.tokenizer, tok_path)
    else:
        train_tokenizer(train, args.vocab, args.tok_chars, tok_path)
    ct = ChatTokenizer(tok_path)
    meta = dict(vocab_size=ct.vocab_size, args=vars(args),
                train=write_split(ct, train, args.max_conv_tokens, os.path.join(args.out, "train")),
                val=write_split(ct, val, args.max_conv_tokens, os.path.join(args.out, "val")))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
