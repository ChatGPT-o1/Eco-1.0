"""Download real-world datasets and turn them into plug-in tasks (data/*.jsonl) for learner.py --tasks.

  python fetch_real.py            # writes data/news.jsonl, data/emotion.jsonl, data/sentiment.jsonl

These are human-written texts the task suite never saw: news headlines (AG News), tweets labelled with an
emotion (dair-ai/emotion) and movie-review sentences (SST-2). Practice questions come from each dataset's train
split and test questions from its test/validation split, so the test measures generalisation to new texts.
"""

from __future__ import annotations

import json
import os
import random

import pandas as pd
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

SPECS = {
    "news": dict(repo="fancyzhx/ag_news", train="data/train-00000-of-00001.parquet",
                 eval="data/test-00000-of-00001.parquet", text="text",
                 labels=["world", "sports", "business", "technology"],
                 prompt="Is this news story about world, sports, business or technology?\n\n{text}\n\n"
                        "Answer with one word: world, sports, business or technology."),
    "emotion": dict(repo="dair-ai/emotion", train="split/train-00000-of-00001.parquet",
                    eval="split/test-00000-of-00001.parquet", text="text",
                    labels=["sadness", "joy", "love", "anger", "fear", "surprise"],
                    prompt="Which emotion does this message express: sadness, joy, love, anger, fear or surprise?\n\n"
                           "\"{text}\"\n\nAnswer with one word."),
    "sentiment": dict(repo="stanfordnlp/sst2", train="data/train-00000-of-00001.parquet",
                      eval="data/validation-00000-of-00001.parquet", text="sentence",
                      labels=["negative", "positive"],
                      prompt="Is this movie review positive or negative?\n\n\"{text}\"\n\nAnswer positive or negative."),
}


def main(n_train=3000, n_eval=600, seed=0):
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(seed)
    for task, s in SPECS.items():
        rows = []
        for split in ("train", "eval"):
            df = pd.read_parquet(hf_hub_download(s["repo"], s[split], repo_type="dataset"))
            idx = list(range(len(df)))
            rng.shuffle(idx)
            for i in idx[: n_train if split == "train" else n_eval]:
                text = " ".join(str(df.iloc[i][s["text"]]).replace("\\", " ").split())[:400]
                rows.append(dict(task=task, question=s["prompt"].format(text=text),
                                 answer=s["labels"][int(df.iloc[i]["label"])], labels=s["labels"], split=split))
        with open(os.path.join(OUT, f"{task}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{task}: {sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'eval' for r in rows)} "
              f"test -> data/{task}.jsonl")


if __name__ == "__main__":
    main()
