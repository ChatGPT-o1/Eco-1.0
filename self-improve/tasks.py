"""Task families for learning on the job. Each family makes problems at a difficulty level and checks answers.

A family is a function (rng, level) -> (question, gold). `check(family, reply, gold)` grades a reply. Levels run
1..5; harder levels mean longer words, bigger numbers or longer lists. Nothing here was in the base model's
training data in this exact form, and four families (zorb, vocab, facts, cipher) follow made-up rules the model
cannot know in advance: it can only learn them from feedback on the job.

Feedback modes (how the environment answers an attempt):
  verify  right/wrong only (a checker, like unit tests)
  reveal  right/wrong plus the correct answer (like a teacher or a user correcting the model)
  none    nothing at all; the learner has to judge itself (majority vote over its own attempts)
"""

from __future__ import annotations

import json
import random
import re
import string
import zlib

WORDS = ["apple", "river", "planet", "garden", "silver", "monkey", "pencil", "rocket", "window", "castle", "forest",
         "dragon", "orange", "bottle", "candle", "jacket", "pirate", "summer", "tunnel", "wizard", "yellow", "zebra",
         "anchor", "basket", "cactus", "dinner", "engine", "falcon", "guitar", "hammer", "island", "jungle", "kitten",
         "lemon", "mirror", "number", "oyster", "parrot", "quartz", "rabbit", "spider", "tomato", "violin", "walrus",
         "cat", "dog", "sun", "map", "cup", "red", "box", "hat", "pen", "owl", "fig", "bus", "ink", "jam", "kid",
         "lake", "moon", "nest", "frog", "gold", "harp", "iron", "kite", "lamp", "mint", "note", "pear", "ring",
         "blanket", "chicken", "diamond", "elephant", "fountain", "hospital", "kangaroo", "mountain", "pineapple",
         "sandwich", "triangle", "umbrella", "vacation", "waterfall", "butterfly", "chocolate", "dinosaur",
         "ant", "bee", "car", "egg", "fox", "gum", "hen", "ice", "jet", "key", "leg", "mud", "net", "oak", "pig",
         "rat", "sky", "toy", "van", "web", "yak", "zip", "arm", "bed", "cow", "dot", "elf", "fan", "hug", "log",
         "bird", "cake", "door", "fish", "goat", "hand", "king", "leaf", "milk", "nose", "park", "rain", "ship",
         "tree", "wolf", "bell", "coat", "duck", "farm", "girl", "hill", "jump", "lion", "mask", "nail", "rope",
         "bread", "chair", "dream", "flame", "grape", "horse", "juice", "knife", "music", "night", "pizza",
         "queen", "sheep", "tiger", "water", "beach", "cloud", "earth", "glass", "heart", "money", "paper",
         "banana", "bridge", "carpet", "doctor", "flower", "button", "circle", "family", "ladder", "market",
         "picture", "rainbow", "teacher", "village", "weather", "brother", "captain", "giraffe", "kitchen"]
COLORS = ["red", "blue", "green", "black", "white", "pink", "brown", "gray", "purple", "orange"]
VOWELS = set("aeiou")


def words_of_len(level: int) -> list[str]:
    lo, hi = {1: (3, 3), 2: (3, 4), 3: (5, 6), 4: (6, 7), 5: (8, 9)}[level]
    return [w for w in WORDS if lo <= len(w) <= hi]


def nums(rng, level, k=1):
    hi = {1: 9, 2: 20, 3: 99, 4: 500, 5: 9999}[level]
    return [rng.randint(1, hi) for _ in range(k)]


# ----------------------------------------------------------------------------------------------- families
# String manipulation

def f_reverse(rng, level):
    w = rng.choice(words_of_len(level))
    return f"Reverse the letters of the word '{w}'.", w[::-1]


def f_upper(rng, level):
    ws = rng.sample(WORDS, min(level, 3))
    s = " ".join(ws)
    return f"Write '{s}' in capital letters.", s.upper()


def f_initials(rng, level):
    ws = rng.sample(WORDS, level + 1)
    return f"Write the first letter of each word, with no spaces: {' '.join(ws)}.", "".join(w[0] for w in ws)


def f_count_letter(rng, level):
    w = rng.choice(words_of_len(level))
    ch = rng.choice(sorted(set(w)))
    return f"How many times does the letter '{ch}' appear in '{w}'?", str(w.count(ch))


def f_sort_letters(rng, level):
    w = rng.choice(words_of_len(level))
    return f"Sort the letters of '{w}' in alphabetical order.", "".join(sorted(w))


def f_shift(rng, level):
    w = rng.choice(words_of_len(min(level, 4)))
    k = 1 if level <= 3 else 2
    out = "".join(string.ascii_lowercase[(ord(c) - 97 + k) % 26] for c in w)
    return f"Replace each letter of '{w}' with the letter {k} place{'s' if k > 1 else ''} later in the alphabet.", out


def f_no_vowels(rng, level):
    w = rng.choice(words_of_len(level))
    return f"Remove all the vowels from '{w}'.", "".join(c for c in w if c not in VOWELS)


def f_double(rng, level):
    w = rng.choice(words_of_len(min(level, 4)))
    return f"Write each letter of '{w}' twice.", "".join(c + c for c in w)


def f_word_len(rng, level):
    w = rng.choice(words_of_len(level))
    return f"How many letters are in the word '{w}'?", str(len(w))


def f_last_letter(rng, level):
    ws = rng.sample(WORDS, level + 1)
    return f"Write the last letter of each word, with no spaces: {' '.join(ws)}.", "".join(w[-1] for w in ws)


# Numbers

def f_add(rng, level):
    a, b = nums(rng, level, 2)
    return f"What is {a} + {b}?", str(a + b)


def f_sub(rng, level):
    a, b = sorted(nums(rng, level, 2), reverse=True)
    return f"What is {a} - {b}?", str(a - b)


def f_mul(rng, level):
    hi = {1: 5, 2: 9, 3: 12, 4: 20, 5: 50}[level]
    a, b = rng.randint(2, hi), rng.randint(2, 9)
    return f"What is {a} times {b}?", str(a * b)


def f_mod(rng, level):
    a = nums(rng, level)[0] + 5
    b = rng.randint(2, 9)
    return f"What is the remainder when {a} is divided by {b}?", str(a % b)


def f_max(rng, level):
    xs = nums(rng, level, level + 2)
    return f"What is the largest number in this list: {', '.join(map(str, xs))}?", str(max(xs))


def f_sum_list(rng, level):
    xs = [rng.randint(1, 9 if level < 4 else 30) for _ in range(level + 1)]
    return f"What is the sum of {', '.join(map(str, xs))}?", str(sum(xs))


def f_sort_nums(rng, level):
    xs = rng.sample(range(1, {1: 10, 2: 20, 3: 50, 4: 100, 5: 1000}[level]), level + 2)
    return f"Sort these numbers from smallest to largest: {', '.join(map(str, xs))}.", ", ".join(map(str, sorted(xs)))


def f_next(rng, level):
    a, d = rng.randint(1, 5 * level), rng.randint(1, 2 + 2 * level)
    seq = [a + i * d for i in range(4)]
    return f"What number comes next: {', '.join(map(str, seq))}, ...?", str(a + 4 * d)


def f_parity(rng, level):
    n = nums(rng, level)[0]
    return f"Is {n} even or odd?", "even" if n % 2 == 0 else "odd"


# Made-up rules: impossible to know in advance, only learnable from feedback on the job

def f_zorb(rng, level):
    """a zorb b = 2a + b"""
    hi = {1: 5, 2: 9, 3: 20, 4: 50, 5: 99}[level]
    a, b = rng.randint(1, hi), rng.randint(1, hi)
    return f"In Zorb math, what is {a} zorb {b}?", str(2 * a + b)


ALIEN = dict(zip(["dog", "cat", "water", "fire", "tree", "house", "sun", "moon", "bread", "friend", "big", "small",
                  "red", "blue", "run", "eat", "sleep", "happy", "cold", "hot"],
                 ["vash", "plim", "oru", "kaz", "tenn", "dulo", "rix", "mev", "brask", "olen", "gorm", "tik",
                  "sulo", "pek", "zaro", "mib", "nesh", "lumo", "frey", "drab"]))


def f_vocab(rng, level):
    w = rng.choice(list(ALIEN)[:4 * level])
    return f"Translate the word '{w}' into Velorian.", ALIEN[w]


FACTS = {"Veloria": "Tamsk", "Orvane": "Lisp", "Kethra": "Bolum", "Zandor": "Vrell", "Mirelia": "Ost",
         "Quorith": "Nabel", "Sylphen": "Durr", "Branvik": "Ellow", "Tovaria": "Pask", "Ulmeth": "Corvi",
         "Ysolde": "Marn", "Draketh": "Fen", "Corvane": "Hosk", "Elthar": "Rimm", "Fennick": "Gald"}


def f_facts(rng, level):
    c = rng.choice(list(FACTS)[:3 * level])
    return f"What is the capital city of {c}?", FACTS[c]


_PERM = list(string.ascii_lowercase)
random.Random(7).shuffle(_PERM)
CIPHER = dict(zip(string.ascii_lowercase, _PERM))


def f_cipher(rng, level):
    w = rng.choice(words_of_len(min(level, 3)))
    return f"Encode '{w}' with the secret code.", "".join(CIPHER[c] for c in w)


# Formatting

def f_json(rng, level):
    keys = rng.sample(["name", "color", "city", "pet", "food"], min(level, 3))
    vals = [rng.choice(WORDS) for _ in keys]
    spec = ", ".join(f"'{k}' set to '{v}'" for k, v in zip(keys, vals))
    return f"Write a JSON object with {spec}. Write only the JSON.", json.dumps(dict(zip(keys, vals)))


def f_compare(rng, level):
    a, b = nums(rng, level, 2)
    if a == b:
        b += 1
    return f"Is {a} bigger than {b}? Answer yes or no.", "yes" if a > b else "no"


FAMILIES = {
    "reverse": f_reverse, "upper": f_upper, "initials": f_initials, "count_letter": f_count_letter,
    "sort_letters": f_sort_letters, "shift": f_shift, "no_vowels": f_no_vowels, "double": f_double,
    "word_len": f_word_len, "last_letter": f_last_letter,
    "add": f_add, "sub": f_sub, "mul": f_mul, "mod": f_mod, "max": f_max, "sum_list": f_sum_list,
    "sort_nums": f_sort_nums, "next": f_next, "parity": f_parity,
    "zorb": f_zorb, "vocab": f_vocab, "facts": f_facts, "cipher": f_cipher,
    "json": f_json, "compare": f_compare,
}
NUMERIC = {"count_letter", "word_len", "add", "sub", "mul", "mod", "max", "sum_list", "next", "zorb"}
MADE_UP = {"zorb", "vocab", "facts", "cipher"}
# Letter-level skills: the base model gets ~0% even on 3-letter words (it reads text in multi-letter chunks), so
# right/wrong feedback alone gives it nothing to learn from.
LETTER_LEVEL = {"reverse", "initials", "sort_letters", "shift", "no_vowels", "double", "last_letter", "upper"}
# Default feedback: when the base model can sometimes succeed, it only gets graded (verify); when it starts at zero
# (made-up rules, letter-level skills) the environment also shows the right answer (reveal), like a teacher.
DEFAULT_FEEDBACK = {f: ("reveal" if f in MADE_UP | LETTER_LEVEL else "verify") for f in FAMILIES}


SUFFIX: dict[str, str] = {}  # per-task override of the instruction appended to every question (plug-ins)


def suffix(family: str = "") -> str:
    return SUFFIX.get(family, " Reply with just the answer.")


# Families whose point is knowing particular items (a vocabulary, a list of facts): the test asks about the same
# items it practised. Every other family keeps ~1 in 5 questions out of practice, so the test measures the rule.
NO_SPLIT = {"vocab", "facts"}


def make(family: str, rng: random.Random, level: int, split: str | None = None) -> tuple[str, str]:
    """A problem. split='train' never returns a held-out question, split='eval' only returns held-out ones."""
    if family in DATA:  # a plugged-in dataset: its own train/test split
        pool = DATA[family]["train"] + DATA[family]["eval"] if split is None else DATA[family][split]
        q, gold = rng.choice(pool)
        return q + suffix(family), gold
    for _ in range(200):
        q, gold = FAMILIES[family](rng, level)
        if split is None or family in NO_SPLIT:
            break
        held_out = zlib.crc32(q.encode()) % 5 == 0
        if held_out == (split == "eval"):
            break
    return q + suffix(family), gold


# ----------------------------------------------------------------------------------------------- plug in any task
# Any task can be added without editing this file (learner.py --tasks FILE ...):
#   FILE.jsonl  one problem per line: {"task": name, "question": ..., "answer": ...}, optionally "labels": [...]
#               (the answer is one of these words: classification) and "split": "train" | "eval" (otherwise ~1 in 5
#               questions is held out for testing by a hash of the question)
#   FILE.py     defines TASKS = {name: fn(rng, level) -> (question, answer)} and/or DATA = {name: {"train": [(q, a)],
#               "eval": [(q, a)]}}; optionally check(name, reply, gold) -> 0.0..1.0, FEEDBACK = {name: "verify" |
#               "reveal" | "none"} and SUFFIX = {name: text appended to each question}. This is how to plug in an environment
#               with a real checker (run the code, query a tool, simulate the game ...).
DATA: dict[str, dict[str, list]] = {}
LABELS: dict[str, list[str]] = {}
CUSTOM_CHECK = {}


def load(path: str) -> list[str]:
    """Register the tasks in a .jsonl or .py file; returns their names."""
    import os
    names: list[str] = []
    if path.endswith(".py"):
        import importlib.util
        import sys
        if os.path.dirname(os.path.abspath(path)) not in sys.path:  # so a plug-in can import its neighbours
            sys.path.append(os.path.dirname(os.path.abspath(path)))
        spec = importlib.util.spec_from_file_location("plugin_" + os.path.basename(path)[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name, d in getattr(mod, "DATA", {}).items():  # a dataset with its own train/test split
            DATA[name] = {"train": list(d["train"]), "eval": list(d["eval"])}
            mod.TASKS = dict(getattr(mod, "TASKS", {}))
            mod.TASKS[name] = (lambda n: lambda rng, level: rng.choice(DATA[n]["train"]))(name)
        SUFFIX.update(getattr(mod, "SUFFIX", {}))
        for name, fn in getattr(mod, "TASKS", {}).items():
            FAMILIES[name] = fn
            DEFAULT_FEEDBACK[name] = getattr(mod, "FEEDBACK", {}).get(name, "verify")
            if hasattr(mod, "check"):
                CUSTOM_CHECK[name] = (lambda n: lambda reply, gold: float(mod.check(n, reply, gold)))(name)
            if getattr(mod, "NUMERIC", None) and name in mod.NUMERIC:
                NUMERIC.add(name)
            names.append(name)
        return names
    default = os.path.splitext(os.path.basename(path))[0]
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("task") or default
            d = DATA.setdefault(t, {"train": [], "eval": []})
            split = r.get("split") or ("eval" if zlib.crc32(r["question"].encode()) % 5 == 0 else "train")
            d["eval" if split in ("eval", "test") else "train"].append((r["question"], str(r["answer"])))
            if r.get("labels"):
                LABELS[t] = [str(x).lower() for x in r["labels"]]
            if t not in names:
                names.append(t)
    for t in names:
        FAMILIES[t] = (lambda t: lambda rng, level: rng.choice(DATA[t]["train"]))(t)
        DEFAULT_FEEDBACK.setdefault(t, "verify")
        if t not in LABELS and all(re.fullmatch(r"-?\d+", a) for _, a in DATA[t]["train"][:200]):
            NUMERIC.add(t)
    return names


# ----------------------------------------------------------------------------------------------- grading

def _norm(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^(the answer is|answer:|answer is)\s*", "", s)
    return s.strip().strip(".!'\"` ").strip()


def extract(family: str, reply: str, keep_case: bool = False) -> str:
    """The single answer a reply commits to, normalized (also used for majority voting)."""
    r = reply.strip()
    if family in LABELS:  # classification: the first allowed label the reply mentions
        hits = [(m.start(), lab) for lab in LABELS[family]
                for m in [re.search(r"\b" + re.escape(lab) + r"\b", r.lower())] if m]
        return min(hits)[1] if hits else ""
    if family in NUMERIC:
        m = re.findall(r"-?\d+", r)
        return m[-1] if m else ""
    if family == "sort_nums":
        return ", ".join(re.findall(r"-?\d+", r.split("\n\n")[0]))
    if family == "json":
        m = re.search(r"\{.*?\}", r, re.S)
        if not m:
            return ""
        try:
            return json.dumps(json.loads(m.group(0)), sort_keys=True)
        except Exception:
            return ""
    if family in ("parity", "compare"):
        m = re.findall(r"\b(even|odd|yes|no)\b", r.lower())
        return m[0] if m else ""
    first = r.split("\n")[0].strip()
    quoted = re.findall(r"[\"'`]([^\"'`]+)[\"'`]", first)
    if quoted and len(first) > len(quoted[-1]) + 2:   # "The reversed word is 'lwo'." -> lwo
        cand = quoted[-1]
    elif ":" in first:                                # "Answer: lwo" -> lwo
        cand = first.rsplit(":", 1)[1]
    else:
        cand = first
    cand = cand.strip().strip(".!'\"` ").strip()
    return cand if keep_case else _norm(cand)


def check(family: str, reply: str, gold: str) -> float:
    if family in CUSTOM_CHECK:
        return CUSTOM_CHECK[family](reply, gold)
    if family == "json":
        return float(extract(family, reply) == json.dumps(json.loads(gold), sort_keys=True))
    if family == "upper":
        return float(extract(family, reply, keep_case=True) == gold)
    return float(extract(family, reply) == _norm(gold))


if __name__ == "__main__":  # print one example per family and self-check the grader on the gold answers
    r = random.Random(0)
    for fam in FAMILIES:
        for lvl in (1, 3, 5):
            q, g = make(fam, r, lvl)
            assert check(fam, g, g) == 1.0, (fam, q, g)
            assert check(fam, f"The answer is {g}.", g) == 1.0 or fam in ("upper",), (fam, g)
        print(f"{fam:13s} {q!r} -> {g!r}")
    print(len(FAMILIES), "families, grader OK")
