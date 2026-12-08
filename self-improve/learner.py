"""A language model that learns on the job: it improves at new tasks from its own attempts and the feedback it gets.

How one round of learning works (every piece is an idea with published evidence behind it):

  1. Attempt.   For each problem the model samples G answers. If episodic memory is on, the most similar
                problems it has already solved are put in front of the question as worked examples, so a lesson
                learned once helps on the very next problem (fast "hippocampal" learning, as in Complementary
                Learning Systems, McClelland et al. 1995).
  2. Feedback.  The environment grades each attempt (verify), or grades it and shows the right answer (reveal),
                or says nothing (none). With no feedback the model grades itself: the majority answer among its
                G attempts counts as right if enough of them agree (TTRL, Zuo et al. 2025), and nothing is
                learned from problems where it disagrees with itself.
  3. Update.    One gradient step on a small LoRA adapter, combining
                  - policy gradient on its own attempts, advantage = reward - mean reward of that problem's
                    group (GRPO without the std division);
                  - supervised learning on the revealed answer when every attempt failed (learning from
                    correction);
                  - consolidation: supervised learning on solved problems WITHOUT the worked examples in front,
                    so knowledge moves from memory into the weights (slow "cortical" learning);
                  - replay of solved problems from earlier tasks, so old skills are not forgotten (replay keeps
                    forgetting low; Rolnick et al. 2019, and RL-style on-policy data forgets less than off-policy
                    SFT, Shenfeld et al. 2025 "RL's Razor");
                  - a KL penalty towards the base model on its own samples (forgetting tracks KL to the base).
  4. Curriculum. Each task family keeps its own difficulty level (1-5): up when it succeeds > 80% of the time,
                down when < 20%, so it always practises at the edge of what it can do.

Metrics follow "learning on the job needs three scores": accuracy on unseen problems, retention of earlier skills
and general ability, and metered cost (attempts, tokens, wall-clock).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as T  # noqa: E402

GENERIC_PROMPTS = [
    "Write one sentence about the ocean.", "What is a good name for a cat?", "Give me a tip for sleeping better.",
    "What color is the sky on a clear day?", "Name three fruits.", "What do bees make?", "Say hello in French.",
    "What is the opposite of hot?", "Write a short greeting for a birthday card.", "Why do we need water?",
    "What is the capital of France?", "How many legs does a spider have?", "What is 2 + 2?",
    "Describe a tree in one sentence.", "What do you use an umbrella for?", "Name a planet in our solar system.",
    "What sound does a dog make?", "Give a synonym for happy.", "What season comes after winter?",
    "Write a polite way to say no.", "What is ice made of?", "Name an animal that can fly.",
    "What is the first letter of the alphabet?", "Suggest a healthy breakfast.",
]


ANCHOR_PROMPTS = [
    "Tell me a fun fact about dolphins.", "What is a good way to start the day?", "Name two colors of the rainbow.",
    "Write a short sentence about rain.", "What do cows eat?", "How do you make tea?", "What is a triangle?",
    "Give me a word that rhymes with cat.", "What is the largest ocean?", "Why do leaves change color?",
    "Write a one-line poem about the moon.", "What is a verb?", "How many days are in a week?",
    "What do plants need to grow?", "Name a musical instrument.", "What is the boiling point of water?",
    "Give an example of a mammal.", "What does a doctor do?", "Suggest a name for a dog.", "What is snow?",
    "Write a thank-you note in one sentence.", "What is the color of grass?", "Name a famous painter.",
    "What do you call a baby cat?", "How do airplanes fly?", "What is a computer?", "Name a sport played with a ball.",
    "What is the sun?", "Give a tip for studying.", "What is a library?", "How many hours are in a day?",
    "What is the opposite of up?", "Describe a beach in one sentence.", "Name a vegetable that is orange.",
    "What is friendship?", "How do you say thank you in Spanish?", "What is a mountain?", "Name a farm animal.",
    "What is the main language spoken in Brazil?", "Give me a simple dinner idea.", "What is electricity?",
    "Name something that is cold.", "What does a teacher do?", "What is a river?", "Write a short apology.",
    "What is the tallest animal?", "What is the color of a banana?", "Why do we sleep?",
] + [q + " Reply with just the answer." for q in [  # the short-answer style of the tasks, on everyday questions
    "How many legs does a cat have?", "What color is snow?", "What is the capital of Italy?",
    "Which is bigger, a mouse or an elephant?", "Is fire hot? Answer yes or no.", "What do birds use to fly?",
    "What is the first month of the year?", "Who wrote Romeo and Juliet?", "What gas do people breathe in?",
    "How many wheels does a bicycle have?", "What is the opposite of big?", "What animal says moo?",
    "What is frozen water called?", "Is a whale a fish or a mammal?", "What fruit is yellow and curved?",
    "What do you call the star at the centre of our solar system?",
]]


# ----------------------------------------------------------------------------------------------- model backend

def spans(lengths, micro: int, max_tokens: int):
    """Consecutive (start, end) chunks of at most `micro` sequences and at most ~max_tokens padded tokens, so long
    inputs (e.g. news articles with worked examples in front) are processed in smaller batches."""
    out, start, longest = [], 0, 0
    for i, n in enumerate(lengths):
        if i > start and (i - start >= micro or max(longest, n) * (i - start + 1) > max_tokens):
            out.append((start, i))
            start, longest = i, 0
        longest = max(longest, n)
    if start < len(lengths):
        out.append((start, len(lengths)))
    return out


class HFBackend:
    """A Hugging Face chat model with a LoRA adapter that holds everything it learns on the job."""

    def __init__(self, name: str, lora_r: int = 16, lr: float = 2e-4, threads: int = 0):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, target_modules="all-linear",
                                                      lora_dropout=0.0))
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in self.tok.get_vocab() \
            else self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.lr = lr
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr,
                                     betas=(0.9, 0.99), weight_decay=0.0)

    # -- prompts
    def prompt_ids(self, question: str, shots: list[tuple[str, str]] = ()) -> list[int]:
        if not self.tok.chat_template:  # a plain completion model: examples, then the question; it continues the text
            text = "".join(f"{q}{a}\n\n" for q, a in shots) + question
            return self.tok(text, add_special_tokens=False).input_ids
        msgs = []
        for q, a in shots:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": question})
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False).input_ids

    def answer_ids(self, answer: str) -> list[int]:
        return self.tok(answer, add_special_tokens=False).input_ids + [self.eos]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # -- batching
    def _pad(self, seqs: list[list[int]]):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            att[i, L - len(s):] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        return ids, att, pos

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], temperature: float, max_new: int, micro: int = 64) -> list[list[int]]:
        self.model.eval()
        outs = []
        for c, e in spans([len(p) + max_new for p in prompts], micro, 16384):
            ids, att, _ = self._pad(prompts[c:e])
            kw = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0) if temperature > 0 \
                else dict(do_sample=False)
            g = self.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new,
                                    eos_token_id=self.eos, pad_token_id=self.pad, **kw)
            for row in g[:, ids.shape[1]:].tolist():
                if self.eos in row:
                    row = row[:row.index(self.eos) + 1]
                outs.append(row)
        self.model.train()
        return outs

    def seq_logp(self, prompts, completions, with_base=False):
        """Per-token log-probs of each completion given its prompt, (B, C) with a mask, optionally also under the
        base model (adapter switched off). Left padding puts every completion at the end of its row, so logits are
        computed only for the last C+1 positions (C = longest completion), not for the whole prompt."""
        seqs = [p + c for p, c in zip(prompts, completions)]
        ids, att, pos = self._pad(seqs)
        C = max(len(c) for c in completions)
        tgt = ids[:, -C:]
        mask = torch.zeros(tgt.shape)
        for i, c in enumerate(completions):
            mask[i, C - len(c):] = 1.0

        def lp_of(model_logits):
            lg = model_logits[:, :-1].float()
            return torch.log_softmax(lg, -1).gather(-1, tgt[..., None]).squeeze(-1)

        lp = lp_of(self.model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=C + 1).logits)
        base_lp = None
        if with_base:
            with torch.no_grad(), self.model.disable_adapter():
                base_lp = lp_of(self.model(input_ids=ids, attention_mask=att, position_ids=pos,
                                           logits_to_keep=C + 1).logits)
        return lp, mask, base_lp

    def state(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items() if "lora" in k}

    def load_state(self, sd):
        self.model.load_state_dict(sd, strict=False)

    def reset_optimizer(self):
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr,
                                     betas=(0.9, 0.99), weight_decay=0.0)


# ----------------------------------------------------------------------------------------------- episodic memory

def bag(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - {"the", "a", "of", "with", "just", "reply", "answer", "is"}


class Memory:
    """Solved problems, retrieved by word overlap with the new question (no task labels needed)."""

    def __init__(self, cap_per_family: int = 300, idf: bool = False, min_score: float = 0.15):
        self.items: list[dict] = []
        self.cap = cap_per_family
        self.count = Counter()
        # idf=True weighs rare words (names, made-up words) more than common ones, so "capital of France" does not
        # match a lesson about "capital of Veloria" just because they share "capital"
        self.idf, self.min_score = idf, min_score

    def add(self, family: str, question: str, answer: str, source: str):
        if self.count[family] >= self.cap:  # reservoir-ish: overwrite a random entry of the same family
            idx = [i for i, it in enumerate(self.items) if it["family"] == family]
            self.items[random.choice(idx)] = dict(family=family, q=question, a=answer, src=source, bag=bag(question))
            return
        self.items.append(dict(family=family, q=question, a=answer, src=source, bag=bag(question)))
        self.count[family] += 1

    def retrieve(self, question: str, k: int, rng: random.Random, exclude_q: str | None = None):
        if not self.items or k <= 0:
            return []
        b = bag(question)
        if self.idf:
            n = len(self.items) + 1
            df = Counter(w for it in self.items for w in it["bag"])
            wt = lambda ws: sum(math.log((n + 1) / (df[w] + 1)) + 0.1 for w in ws)  # noqa: E731
        else:
            wt = len
        scored = []
        for it in self.items:
            if it["q"] == exclude_q:
                continue
            scored.append((wt(b & it["bag"]) / (wt(b | it["bag"]) or 1) + 1e-3 * rng.random(), it))
        scored.sort(key=lambda x: -x[0])
        return [(it["q"], it["a"]) for s, it in scored[:k] if s > self.min_score]

    def sample(self, n: int, rng: random.Random, families=None, exclude=None, sources=None):
        pool = [it for it in self.items if (families is None or it["family"] in families)
                and (exclude is None or it["family"] not in exclude) and (sources is None or it["src"] in sources)]
        if not pool:
            return []
        by = defaultdict(list)
        for it in pool:
            by[it["family"]].append(it)
        fams = list(by)
        return [rng.choice(by[rng.choice(fams)]) for _ in range(n)]  # balanced over families

    def to_json(self):
        return [{k: v for k, v in it.items() if k != "bag"} for it in self.items]

    @classmethod
    def from_json(cls, items, cap=300):
        m = cls(cap)
        for it in items:
            m.add(it["family"], it["q"], it["a"], it["src"])
        return m


# ----------------------------------------------------------------------------------------------- the learner

class Learner:
    def __init__(self, backend: HFBackend, args):
        self.b = backend
        self.a = args
        self.mem = Memory()
        self.level = defaultdict(lambda: 1)
        self.ema = defaultdict(lambda: 0.5)
        self.cost = Counter()
        self.rng = random.Random(args.seed)
        self.anchors = []  # (prompt ids, base model's own answer ids): self-generated replay of general behaviour
        if getattr(args, "anchor", 0):
            with backend.model.disable_adapter():
                ps = [backend.prompt_ids(q) for q in ANCHOR_PROMPTS]
                outs = backend.generate(ps, 0.0, 48)
            self.anchors = [(p, o) for p, o in zip(ps, outs) if o]

    def shots(self, q):
        return self.mem.retrieve(q, self.a.shots, self.rng, exclude_q=q) if self.a.memory else []

    def update(self, family: str, feedback: str, replay_exclude=None):
        """One round: attempt P problems G times each, get feedback, take one gradient step. Returns stats."""
        a, b, rng = self.a, self.b, self.rng
        lvl = self.level[family]
        probs = [T.make(family, rng, lvl, 'train') for _ in range(a.problems)]
        ctx = [self.shots(q) for q, _ in probs]
        # some attempts can be made without the worked examples, so the policy gradient also trains answering
        # from the weights alone (otherwise practice can lean on memory and the weights learn little)
        n_plain = int(round(a.group * getattr(a, "plain_frac", 0.0)))
        prompts = [b.prompt_ids(q, s if j >= n_plain else []) for (q, _), s in zip(probs, ctx) for j in range(a.group)]
        outs = b.generate(prompts, a.temperature, a.max_new)
        texts = [b.decode(o) for o in outs]
        self.cost["attempts"] += len(outs)
        self.cost["gen_tokens"] += sum(map(len, outs))

        # ---- try harder when stuck: with right/wrong feedback, a problem where all G attempts failed gives no
        # learning signal. Sample `explore` more attempts for it; if one succeeds, swap it into the group so the
        # policy gradient has a success to move towards (best-of-K exploration, as in rejection-sampling fine-tuning).
        if getattr(a, "explore", 0) and feedback == "verify":
            stuck = [i for i, (q, gold) in enumerate(probs)
                     if not any(T.check(family, t, gold) for t in texts[i * a.group:(i + 1) * a.group])]
            if stuck:
                extra = b.generate([prompts[i * a.group] for i in stuck for _ in range(a.explore)],
                                   a.temperature, a.max_new)
                self.cost["attempts"] += len(extra)
                self.cost["gen_tokens"] += sum(map(len, extra))
                for j, i in enumerate(stuck):
                    for o in extra[j * a.explore:(j + 1) * a.explore]:
                        t = b.decode(o)
                        if T.check(family, t, probs[i][1]):
                            outs[i * a.group], texts[i * a.group] = o, t
                            self.cost["explore_rescues"] += 1
                            break

        # ---- feedback -> rewards
        R = torch.zeros(a.problems, a.group)
        true_R = torch.zeros(a.problems, a.group)
        corrections = []  # (question, gold) when every attempt failed and the answer was revealed
        for i, (q, gold) in enumerate(probs):
            ts = texts[i * a.group:(i + 1) * a.group]
            true = [T.check(family, t, gold) for t in ts]
            true_R[i] = torch.tensor(true)
            if feedback in ("verify", "reveal"):
                R[i] = true_R[i]
                if feedback == "reveal" and max(true) == 0:
                    corrections.append((q, gold))
            else:  # none: majority vote over its own extracted answers
                ex = [T.extract(family, t) for t in ts]
                top, n = Counter(e for e in ex if e).most_common(1)[0] if any(ex) else ("", 0)
                if n / a.group >= a.vote_threshold:
                    R[i] = torch.tensor([float(e == top) for e in ex])
            # successes go to episodic memory (self-judged ones too, in none mode, when the vote is confident)
            for j, t in enumerate(ts):
                if R[i, j] > 0:
                    self.mem.add(family, q, t.strip(), "self")
                    break
            if feedback == "reveal" and max(true) == 0:
                self.mem.add(family, q, gold, "revealed")

        # ---- curriculum on the real success rate when it is known, else on the self-judged one
        signal = true_R if feedback != "none" else R
        self.ema[family] = 0.7 * self.ema[family] + 0.3 * float(signal.mean())
        if self.ema[family] > 0.8 and lvl < 5:
            self.level[family] += 1
            self.ema[family] = 0.5
        elif self.ema[family] < 0.2 and lvl > 1:
            self.level[family] -= 1
            self.ema[family] = 0.5

        # ---- build the loss
        adv = (R - R.mean(1, keepdim=True)).view(-1)
        pg_idx = [k for k in range(len(outs)) if adv[k] != 0 and len(outs[k]) > 0]
        new = []  # (prompt ids, answer ids): what this round teaches
        for q, gold in corrections:
            new.append((b.prompt_ids(q, ctx[[p[0] for p in probs].index(q)]), b.answer_ids(gold)))
            new.append((b.prompt_ids(q), b.answer_ids(gold)))
        if a.consolidate:  # solved problems of this family, without the worked examples in front
            for it in self.mem.sample(a.consolidate, rng, families={family}):
                new.append((b.prompt_ids(it["q"]), b.answer_ids(it["a"])))
        keep = []  # what it must not forget
        if a.replay:  # only what it actually got right itself (or a user taught it): rehearsing answers to a task it
            # never learned would spend the update on that task instead of protecting anything
            for it in self.mem.sample(a.replay, rng, exclude={family} | (replay_exclude or set()),
                                      sources={"self", "user"}):
                keep.append((b.prompt_ids(it["q"]), b.answer_ids(it["a"])))
        if self.anchors and a.anchor:
            keep += rng.sample(self.anchors, min(a.anchor, len(self.anchors)))
        # new lessons and rehearsal each get their own average, so a long rehearsal list cannot drown a lesson
        sft = new + keep
        w_sft = [1.0 / max(len(new), 1)] * len(new) + [a.keep_weight / max(len(keep), 1)] * len(keep)

        b.opt.zero_grad(set_to_none=True)
        n_pg = max(len(pg_idx), 1)
        stats = dict(pg=0.0, sft=0.0, kl=0.0)
        for c, e in spans([len(prompts[k]) + len(outs[k]) for k in pg_idx], a.micro, a.max_tokens):
            ks = pg_idx[c:e]
            lp, m, blp = b.seq_logp([prompts[k] for k in ks], [outs[k] for k in ks], with_base=a.kl > 0)
            seq_mean = (lp * m).sum(1) / m.sum(1).clamp(min=1)
            loss = -(adv[ks] * seq_mean).sum() / n_pg
            if blp is not None:
                d = (blp - lp)
                kl = (((d.exp() - d - 1) * m).sum(1) / m.sum(1).clamp(min=1)).sum() / n_pg
                loss = loss + a.kl * kl
                stats["kl"] += float(kl)
            loss.backward()
            stats["pg"] += float(loss.detach())
        def sft_backward():
            tot = 0.0
            for c, e in spans([len(p) + len(y) for p, y in sft], a.micro, a.max_tokens):
                chunk = sft[c:e]
                lp, m, _ = b.seq_logp([p for p, _ in chunk], [y for _, y in chunk])
                w = torch.tensor(w_sft[c:e])
                loss = -a.sft_coef * (w * (lp * m).sum(1) / m.sum(1).clamp(min=1)).sum()
                loss.backward()
                tot += float(loss.detach())
            return tot

        stats["sft"] = sft_backward()
        params = [p for p in b.model.parameters() if p.requires_grad]
        if pg_idx or sft:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            b.opt.step()
        for _ in range(a.inner_steps - 1 if sft else 0):  # extra passes over the supervised part only
            b.opt.zero_grad(set_to_none=True)
            sft_backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            b.opt.step()
        self.cost["train_seqs"] += len(pg_idx) + len(sft)
        return dict(family=family, level=lvl, reward=float(true_R.mean()), self_reward=float(R.mean()),
                    n_pg=len(pg_idx), n_new=len(new), n_keep=len(keep), n_corr=len(corrections), **stats)

    # ------------------------------------------------------------------------------------------- evaluation
    def evaluate(self, families, n: int, level: int, use_memory: bool, seed: int = 12345):
        """Greedy accuracy on fixed fresh problems (same problems every time for a given seed and level)."""
        b = self.b
        items = []
        for f in families:
            r = random.Random(f"{seed}-{f}-{level}")
            if f in T.DATA:  # a dataset: n different test questions (no repeats)
                pool = T.DATA[f]["eval"]
                items += [(f, q + T.suffix(f), g) for q, g in r.sample(pool, min(n, len(pool)))]
                continue
            for _ in range(n):
                q, g = T.make(f, r, level, 'eval')
                items.append((f, q, g))
        prompts = [b.prompt_ids(q, self.mem.retrieve(q, self.a.shots, random.Random(0), exclude_q=q)
                                if use_memory else []) for f, q, g in items]
        outs = b.generate(prompts, 0.0, self.a.max_new)
        acc = defaultdict(list)
        for (f, q, g), o in zip(items, outs):
            acc[f].append(T.check(f, b.decode(o), g))
        return {f: sum(v) / len(v) for f, v in acc.items()}

    @torch.no_grad()
    def drift(self, ref_answers):
        """General-ability check: how much less likely the model finds the base model's own answers to everyday
        prompts (mean per-token NLL increase in nats). 0 = unchanged; small = general ability kept."""
        b = self.b
        b.model.eval()
        ps = [b.prompt_ids(q) for q in GENERIC_PROMPTS]
        lp, m, blp = b.seq_logp(ps, ref_answers, with_base=True)
        b.model.train()
        return float(((blp - lp) * m).sum() / m.sum())


def base_reference_answers(b: HFBackend, max_new=40):
    with b.model.disable_adapter():
        outs = b.generate([b.prompt_ids(q) for q in GENERIC_PROMPTS], 0.0, max_new)
    return outs


# ----------------------------------------------------------------------------------------------- experiments

def add_common(ap):
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--problems", type=int, default=16, help="problems per update")
    ap.add_argument("--group", type=int, default=4, help="attempts per problem")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--kl", type=float, default=0.05)
    ap.add_argument("--sft-coef", type=float, default=1.0)
    ap.add_argument("--consolidate", type=int, default=8, help="memory items of the current task trained without examples")
    ap.add_argument("--replay", type=int, default=16, help="memory items from earlier tasks per update")
    ap.add_argument("--anchor", type=int, default=8, help="everyday prompts with the base model's own answers per update")
    ap.add_argument("--keep-weight", type=float, default=0.5, help="weight of rehearsal (replay + anchors) vs new lessons")
    ap.add_argument("--inner-steps", type=int, default=3, help="gradient steps per update on the supervised part")
    ap.add_argument("--memory", type=int, default=1, help="1 = put retrieved solved problems in front of questions")
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--vote-threshold", type=float, default=0.5)
    ap.add_argument("--plain-frac", type=float, default=0.0,
                    help="fraction of each problem's attempts made without memory examples in front")
    ap.add_argument("--explore", type=int, default=0, help="extra attempts on problems where all attempts failed (verify)")
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=3000, help="padded tokens per training micro-batch (memory)")
    ap.add_argument("--eval-n", type=int, default=24)
    ap.add_argument("--eval-level", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="*", default=[], help="plug-in task files (.jsonl datasets or .py environments)")


def cmd_stream(args):
    """Learn a stream of task families one after another; evaluate all families after each one."""
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    b = HFBackend(args.model, args.lora_r, args.lr, args.threads)
    L = Learner(b, args)
    if args.start:  # keep learning from where an earlier run stopped
        st = torch.load(args.start, weights_only=False)
        b.load_state(st["lora"])
        L.mem = Memory.from_json(st["memory"])
        for f, v in st.get("levels", {}).items():
            L.level[f] = v
    fb = dict(T.DEFAULT_FEEDBACK)
    for spec in args.feedback or []:
        f, mode = spec.split("=")
        fb[f] = mode
    stream = args.families
    all_f = list(dict.fromkeys(stream + (args.watch or [])))
    log = open(os.path.join(args.out, "log.jsonl"), "w")
    ref = base_reference_answers(b)
    t0 = time.time()

    def snapshot(tag, mem_too):
        acc_w = L.evaluate(all_f, args.eval_n, args.eval_level, use_memory=False)
        rec = dict(tag=tag, minutes=(time.time() - t0) / 60, acc_weights=acc_w, drift=L.drift(ref),
                   cost=dict(L.cost), levels=dict(L.level), memory=len(L.mem.items))
        if mem_too:
            rec["acc_memory"] = L.evaluate(all_f, args.eval_n, args.eval_level, use_memory=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        line = " ".join(f"{f}:{100 * acc_w[f]:.0f}" for f in all_f)
        print(f"== {tag} ({rec['minutes']:.1f} min, drift {rec['drift']:.3f}) weights-only: {line}", flush=True)
        if mem_too:
            print("   with memory: " + " ".join(f"{f}:{100 * rec['acc_memory'][f]:.0f}" for f in all_f), flush=True)
        return rec

    snapshot("start", mem_too=False)
    for k, fam in enumerate(stream):
        rewards, t_fam = [], time.time()
        for u in range(args.updates):
            st = L.update(fam, fb[fam])
            log.write(json.dumps(dict(update=u, minutes=(time.time() - t0) / 60, **st)) + "\n")
            rewards.append(st["self_reward"] if fb[fam] == "none" else st["reward"])
            # practise until it has it: two rounds in a row at the target success rate, at the test difficulty
            done = bool(args.until) and u + 1 >= args.min_updates and len(rewards) >= 2 \
                and sum(rewards[-2:]) / 2 >= args.until and L.level[fam] >= args.eval_level
            if args.eval_every and (u + 1) % args.eval_every == 0:
                cur = L.evaluate([fam], args.eval_n, args.eval_level, use_memory=False)[fam]
                log.write(json.dumps(dict(curve=fam, update=u + 1, acc=cur)) + "\n")
                print(f"     {fam} after {u + 1} updates: weights-only acc {100 * cur:.0f}%", flush=True)
            if u % 4 == 0 or u == args.updates - 1 or done:
                print(f"  {fam} [{fb[fam]}] u{u} lvl {st['level']} reward {st['reward']:.2f} "
                      f"self {st['self_reward']:.2f} pg {st['n_pg']} new {st['n_new']} keep {st['n_keep']} kl {st['kl']:.3f} "
                      f"{(time.time() - t0) / 60:.1f} min{' (has it: moving on)' if done else ''}", flush=True)
            if args.minutes and time.time() - t_fam >= 60 * args.minutes:
                print(f"  {fam}: practice time budget of {args.minutes:g} min used up after {u + 1} updates", flush=True)
                break
            if done:
                break
        snapshot(f"after {k + 1}:{fam}", mem_too=(k == len(stream) - 1) and bool(args.memory))
    torch.save(dict(lora=b.state(), memory=L.mem.to_json(), levels=dict(L.level), args=vars(args)),
               os.path.join(args.out, "learner.pt"))
    print(f"done in {(time.time() - t0) / 60:.1f} min; cost {dict(L.cost)}")


def cmd_l2l(args):
    """Learning to learn: learn held-out families from the base model vs from an experienced learner."""
    os.makedirs(args.out, exist_ok=True)
    b = HFBackend(args.model, args.lora_r, args.lr, args.threads)
    exp = torch.load(args.experienced, weights_only=False)
    fresh_state = b.state()
    res = {}
    log = open(os.path.join(args.out, "l2l.jsonl"), "w")
    for fam in args.families:
        for who in ("fresh", "experienced"):
            torch.manual_seed(args.seed)
            L = Learner(b, args)
            if who == "experienced":
                b.load_state(exp["lora"])
                L.mem = Memory.from_json(exp["memory"])
            else:
                b.load_state(fresh_state)
            b.reset_optimizer()
            curve = [L.evaluate([fam], args.eval_n, args.eval_level, use_memory=False)[fam]]
            for u in range(args.updates):
                L.update(fam, T.DEFAULT_FEEDBACK[fam], replay_exclude=None)
                if (u + 1) % args.eval_every == 0:
                    curve.append(L.evaluate([fam], args.eval_n, args.eval_level, use_memory=False)[fam])
            res.setdefault(fam, {})[who] = curve
            log.write(json.dumps(dict(family=fam, who=who, curve=curve, cost=dict(L.cost))) + "\n")
            log.flush()
            print(f"{fam:13s} {who:11s} " + " ".join(f"{100 * x:.0f}" for x in curve), flush=True)
    print(json.dumps(res))


def cmd_practice(args):
    """Self-directed practice: the learner decides what to practise. Each family keeps a fast and a slow average of
    its success; their gap is the learning progress. It practises the family with the most progress (plus some
    exploration), so time goes where it is still improving rather than where it has mastered or is stuck."""
    os.makedirs(args.out, exist_ok=True)
    b = HFBackend(args.model, args.lora_r, args.lr, args.threads)
    L = Learner(b, args)
    if args.start:
        st = torch.load(args.start, weights_only=False)
        b.load_state(st["lora"])
        L.mem = Memory.from_json(st["memory"])
        for f, v in st.get("levels", {}).items():
            L.level[f] = v
    fams = args.families
    fast, slow, n = defaultdict(float), defaultdict(float), Counter()
    log = open(os.path.join(args.out, "practice.jsonl"), "w")
    before = L.evaluate(fams, args.eval_n, args.eval_level, use_memory=False)
    print("before: " + " ".join(f"{f}:{100 * before[f]:.0f}" for f in fams), flush=True)
    t0 = time.time()
    for u in range(args.updates):
        untried = [f for f in fams if n[f] == 0]
        if untried:
            fam = untried[0]
        elif L.rng.random() < 0.2:
            fam = L.rng.choice(fams)
        else:
            fam = max(fams, key=lambda f: abs(fast[f] - slow[f]) + 0.05 / math.sqrt(n[f]))
        stt = L.update(fam, T.DEFAULT_FEEDBACK[fam])
        r = stt["reward"]
        fast[fam] = r if n[fam] == 0 else 0.5 * fast[fam] + 0.5 * r
        slow[fam] = r if n[fam] == 0 else 0.9 * slow[fam] + 0.1 * r
        n[fam] += 1
        log.write(json.dumps(dict(update=u, chosen=fam, progress=abs(fast[fam] - slow[fam]), **stt)) + "\n")
        log.flush()
        print(f"  u{u} practised {fam} (lvl {stt['level']}, reward {r:.2f}) "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    after = L.evaluate(fams, args.eval_n, args.eval_level, use_memory=False)
    print("after:  " + " ".join(f"{f}:{100 * after[f]:.0f}" for f in fams), flush=True)
    print("time spent: " + " ".join(f"{f}:{n[f]}" for f in fams), flush=True)
    log.write(json.dumps(dict(before=before, after=after, counts=dict(n))) + "\n")
    torch.save(dict(lora=b.state(), memory=L.mem.to_json(), levels=dict(L.level), args=vars(args)),
               os.path.join(args.out, "learner.pt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stream")
    add_common(s)
    s.add_argument("--families", nargs="+", required=True)
    s.add_argument("--watch", nargs="*", help="extra families to evaluate but never train (zero-shot transfer)")
    s.add_argument("--feedback", nargs="*", help="override feedback mode, e.g. add=none")
    s.add_argument("--updates", type=int, default=12, help="updates per family (the most, with --until)")
    s.add_argument("--until", type=float, default=0.0,
                   help="move on to the next family once two updates in a row reach this success rate (0 = never)")
    s.add_argument("--min-updates", type=int, default=3)
    s.add_argument("--eval-every", type=int, default=0, help="also evaluate the current family every N updates")
    s.add_argument("--minutes", type=float, default=0, help="practice time budget per family in minutes (0 = none)")
    s.add_argument("--start", help="learner.pt to continue from (default: the plain base model)")
    l2 = sub.add_parser("l2l")
    add_common(l2)
    l2.add_argument("--experienced", required=True, help="learner.pt from a stream run")
    l2.add_argument("--families", nargs="+", required=True)
    l2.add_argument("--updates", type=int, default=12)
    l2.add_argument("--eval-every", type=int, default=4)
    pr = sub.add_parser("practice")
    add_common(pr)
    pr.add_argument("--start", help="learner.pt to continue from")
    pr.add_argument("--families", nargs="+", required=True)
    pr.add_argument("--updates", type=int, default=40)
    args = ap.parse_args()
    for path in args.tasks:
        print(f"plugged in {T.load(path)} from {path}", flush=True)
    {"stream": cmd_stream, "l2l": cmd_l2l, "practice": cmd_practice}[args.cmd](args)


if __name__ == "__main__":
    main()
