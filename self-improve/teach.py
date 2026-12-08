"""Teach the model yourself: ask it anything, correct it, and it learns on the spot.

  python -I teach.py --learner runs/main/learner.pt          # start from what it learned overnight
  python -I teach.py                                         # or from the plain base model

Commands while chatting:
  <question>             ask; it answers using its weights plus the most similar things it already learned
  /no <right answer>     its last answer was wrong; it stores the correction and updates its weights now
  /yes                   its last answer was right; it reinforces it
  /teach <q> = <a>       teach a fact or rule directly
  /forget-test           re-ask everything you taught, without memory (shows what reached the weights)
  /sleep                 replay everything taught so far into the weights (consolidation)
  /plain <question>      answer from the weights alone, without memory
  /save <path>           save weights + memory
  /quit

Each correction is a small LoRA update (repeated until the weights alone give the taught answer, up to 24 steps): the
correction itself, the same question with retrieved examples, a few replayed older lessons and a few of the base
model's own everyday answers (so it doesn't forget how to talk). Memory makes a lesson usable at once, even for
reworded questions; the weight update makes it stick without memory.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learner import HFBackend, Learner, Memory, spans  # noqa: E402


# Everyday questions near the kinds of things people teach. When a lesson is taught, the most similar of these are
# rehearsed with the base model's own answers, so "the capital of Veloria is Tamsk" does not turn every capital into
# Tamsk (locality, as in knowledge-editing work). France and Japan are left out on purpose: the demo checks them.
NEIGHBOURS = [f"What is the capital of {c}?" for c in
              ["Italy", "Germany", "Spain", "Canada", "Egypt", "Kenya", "China", "Australia", "Mexico", "India",
               "Russia", "Greece", "Peru", "Norway", "Turkey", "Argentina"]] + [
    "Who wrote Hamlet?", "Who painted the Mona Lisa?", "Who was the first person to walk on the moon?",
    "Who invented the telephone?", "Who is the main character in Harry Potter?", "Who was Albert Einstein?",
    "What is a robin?", "What is a sparrow?", "What is a penguin?", "What is a tulip?", "What is a violin?",
    "What does an owl do at night?", "What do bats do at night?", "What do cats like to eat?",
    "What is the largest planet?", "What is the longest river in the world?", "How many continents are there?",
    "What language is spoken in Germany?", "What currency is used in the United Kingdom?",
    "What is the tallest mountain in the world?", "What is the chemical symbol for gold?",
    "Who is the captain of a ship?", "What does a pilot do?", "What is a starship?",
]


def neighbour_answers(b) -> list[tuple[str, list[int], list[int]]]:
    with b.model.disable_adapter():
        ps = [b.prompt_ids(q) for q in NEIGHBOURS]
        outs = b.generate(ps, 0.0, 48)
    return [(q, p, o) for q, p, o in zip(NEIGHBOURS, ps, outs) if o]


def _bag(text):
    import re
    return set(re.findall(r"[a-z]+", text.lower())) - {"the", "a", "an", "of", "is", "what", "who", "do", "does"}


def recalled(L: Learner, q: str, a: str) -> bool:
    return _n(a) in _n(answer(L, q, use_memory=False))


def _n(s: str) -> str:
    return " ".join(s.lower().replace(".", " ").replace(",", " ").split())


def learn_pairs(L: Learner, pairs: list[tuple[str, str]], max_steps: int = 24, check_every: int = 4) -> int:
    """Online supervised update on taught (question, answer) pairs, with replay and anchors. Keeps stepping until
    the weights alone reproduce every taught answer (checked every few steps), up to max_steps. Returns steps."""
    b, rng = L.b, L.rng
    batch = []
    for q, ans in pairs:
        L.mem.add("taught", q, ans, "user")
        for _ in range(3):  # the new lesson weighs more than the replayed ones
            batch += [(b.prompt_ids(q), b.answer_ids(ans)), (b.prompt_ids(q, L.shots(q)), b.answer_ids(ans))]
    for it in L.mem.sample(8, rng, exclude=set()):
        batch.append((b.prompt_ids(it["q"]), b.answer_ids(it["a"])))
    if L.anchors:
        batch += rng.sample(L.anchors, min(8, len(L.anchors)))
    for q, _ in pairs:  # the 4 most similar everyday questions keep their original answers
        qb = _bag(q)
        near = sorted(L.neighbours, key=lambda n: -len(qb & _bag(n[0])) / (len(qb | _bag(n[0])) or 1))[:4]
        for _, p, o in near:
            batch += [(p, o), (p, o)]
    params = [p for p in b.model.parameters() if p.requires_grad]
    for step in range(max_steps):
        b.opt.zero_grad(set_to_none=True)
        for c, e in spans([len(p) + len(y) for p, y in batch], 16, 3000):  # small chunks keep memory low
            lp, m, _ = b.seq_logp([p for p, _ in batch[c:e]], [y for _, y in batch[c:e]])
            loss = -((lp * m).sum(1) / m.sum(1).clamp(min=1)).sum() / len(batch)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        b.opt.step()
        if (step + 1) % check_every == 0 and all(recalled(L, q, a) for q, a in pairs):
            break
    return step + 1


def sleep(L: Learner, rounds: int = 3) -> int:
    """Consolidate everything taught so far into the weights (offline replay, like sleep)."""
    taught = [(it["q"], it["a"]) for it in L.mem.items if it["family"] == "taught"]
    steps = 0
    for _ in range(rounds):
        for c in range(0, len(taught), 4):
            steps += learn_pairs(L, taught[c:c + 4], max_steps=8)
    return steps


def answer(L: Learner, q: str, use_memory=True) -> str:
    shots = L.mem.retrieve(q, L.a.shots, random.Random(0), exclude_q=None) if use_memory else []
    out = L.b.generate([L.b.prompt_ids(q, shots)], 0.0, 64)[0]
    return L.b.decode(out).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learner", help="learner.pt from learner.py (omit to start from the base model)")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--script", help="run commands from a text file (one per line) instead of the keyboard")
    args = ap.parse_args()
    saved = torch.load(args.learner, weights_only=False) if args.learner else None
    cfg = dict(saved["args"]) if saved else {}
    cfg.update(seed=0, anchor=8, shots=3, memory=1)
    model = cfg.get("model", args.model)
    b = HFBackend(model, cfg.get("lora_r", 16), cfg.get("lr", 3e-4), threads=4)
    L = Learner(b, types.SimpleNamespace(**cfg))
    L.neighbours = neighbour_answers(b)
    L.mem.idf, L.mem.min_score = True, 0.45  # recall a lesson only for questions that are really about it
    if saved:
        b.load_state(saved["lora"])
        L.mem = Memory.from_json(saved["memory"])
        L.mem.idf, L.mem.min_score = True, 0.45
    print(f"model {model}; {len(L.mem.items)} things in memory. Type a question, or /help.")
    taught, last_q, last_a = [], None, None
    lines = open(args.script).read().splitlines() if args.script else None
    while True:
        if lines is not None:
            if not lines:
                break
            line = lines.pop(0)
            print(f"> {line}")
        else:
            try:
                line = input("> ").strip()
            except EOFError:
                break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/help":
            print(__doc__)
        elif line.startswith("/no ") and last_q:
            right = line[4:].strip()
            n = learn_pairs(L, [(last_q, right)])
            taught.append((last_q, right))
            print(f"(learned in {n} steps) now: {answer(L, last_q, use_memory=False)!r} without memory, "
                  f"{answer(L, last_q)!r} with memory")
        elif line == "/yes" and last_q:
            learn_pairs(L, [(last_q, last_a)], max_steps=2)
            taught.append((last_q, last_a))
            print("(reinforced)")
        elif line.startswith("/teach ") and "=" in line:
            q, a = [x.strip() for x in line[7:].split("=", 1)]
            n = learn_pairs(L, [(q, a)])
            taught.append((q, a))
            print(f"(learned in {n} steps) {q!r} -> {answer(L, q, use_memory=False)!r} from weights alone")
        elif line == "/forget-test":
            ok = 0
            for q, a in taught:
                got = answer(L, q, use_memory=False)
                ok += _n(a) in _n(got)
                print(f"  {q!r}: {got!r} (taught {a!r})")
            print(f"  {ok}/{len(taught)} recalled from weights alone")
        elif line.startswith("/plain "):
            print(answer(L, line[7:].strip(), use_memory=False) + "   (weights only, no memory)")
        elif line == "/sleep":
            print(f"(slept: {sleep(L)} consolidation steps over {len(taught)} lessons)")
        elif line.startswith("/save "):
            path = line[6:].strip()
            torch.save(dict(lora=b.state(), memory=L.mem.to_json(), levels={}, args=cfg), path)
            print(f"saved to {path}")
        else:
            last_q, last_a = line, answer(L, line)
            print(last_a)


if __name__ == "__main__":
    main()
