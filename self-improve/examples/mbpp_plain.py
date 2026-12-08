"""Plug-in: MBPP for plain code-completion models (no chat), e.g. bigcode/tiny_starcoder_py.

  python learner.py stream --model bigcode/tiny_starcoder_py --tasks examples/mbpp_plain.py --families mbpp_plain ...

The problem and one of its tests go in a docstring; the model continues with code. Its reply is cut after the
first function (and anything it needs above it), then run against all the problem's tests like code_tasks.py.
"""

import json
import re

import pandas as pd
from huggingface_hub import hf_hub_download

from code_tasks import run_tests  # same sandbox: separate process, time/memory/file-size limits


def _load(split):
    return pd.read_parquet(hf_hub_download("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet",
                                           repo_type="dataset"))


def _item(row):
    tests = list(row["test_list"])
    q = f'"""\n{row["text"]}\n{tests[0]}\n"""\n'
    return q, json.dumps({"tests": tests, "setup": row["test_setup_code"] or ""})


DATA = {"mbpp_plain": {"train": [_item(r) for s in ("train", "validation", "prompt") for _, r in _load(s).iterrows()],
                       "eval": [_item(r) for _, r in _load("test").iterrows()]}}
FEEDBACK = {"mbpp_plain": "verify"}
SUFFIX = {"mbpp_plain": ""}


def first_function(text):
    """Keep imports/helpers up to and including the first top-level def, stop at the next top-level statement."""
    out, seen_def = [], False
    for line in text.split("\n"):
        top = line[:1] not in ("", " ", "\t")
        if top and seen_def and not line.startswith(("def ", "@")):
            break
        if top and line.startswith("def ") and seen_def:
            break
        if line.startswith("def "):
            seen_def = True
        out.append(line)
    return "\n".join(out)


def check(name, reply, gold):
    g = json.loads(gold)
    return float(run_tests(first_function(reply), g["tests"], g["setup"]))
