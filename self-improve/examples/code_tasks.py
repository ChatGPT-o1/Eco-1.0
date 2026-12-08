"""Plug-in: write Python functions, graded by running them against unit tests (MBPP, Austin et al. 2021).

  python learner.py stream --tasks examples/code_tasks.py --families mbpp ...

Practice problems come from MBPP's train/validation/prompt splits (474), test problems from its test split (500),
so the test measures writing code for problems it never practised. The model's code is run in a separate Python
process with a time, memory and file-size limit; it passes when every assert of the problem passes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd
from huggingface_hub import hf_hub_download


def _load(split):
    return pd.read_parquet(hf_hub_download("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet",
                                           repo_type="dataset"))


def _item(row):
    tests = list(row["test_list"])
    q = (f"{row['text']}\nYour code should pass this test:\n{tests[0]}\n"
         "Write the Python function in a ```python code block.")
    return q, json.dumps({"tests": tests, "setup": row["test_setup_code"] or ""})


DATA = {"mbpp": {"train": [_item(r) for s in ("train", "validation", "prompt") for _, r in _load(s).iterrows()],
                 "eval": [_item(r) for _, r in _load("test").iterrows()]}}
FEEDBACK = {"mbpp": "verify"}  # only pass/fail from the tests: the reference solution is never shown
SUFFIX = {"mbpp": ""}


def extract_code(reply: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    if m:
        return m[0]
    m = re.search(r"```(?:python|py)?\s*\n(.*)", reply, re.S)  # unterminated block (ran out of tokens)
    return m.group(1) if m else reply


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def run_tests(code: str, tests: list[str], setup: str = "", timeout: float = 10.0) -> bool:
    prog = f"{setup}\n{code}\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w") as fh:
            fh.write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout,
                               preexec_fn=_limits, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0


def check(name, reply, gold):
    g = json.loads(gold)
    return float(run_tests(extract_code(reply), g["tests"], g["setup"]))
