# self-improve: a model that learns on the job

A small language model that gets better at new tasks while it works. It learns from its own attempts and from
whatever feedback the world gives back, and it keeps what it learned without forgetting how to talk.

This is the "learning on the job" part of the SSI hypothesis. Ilya Sutskever's public view (Dwarkesh Patel
interview, Nov 2025) has three parts:

- today's models generalise far worse than people;
- the fix is continual learning: a system that is deployed and keeps learning on the job;
- emotions may work like a value function.

SSI has published no method. This folder is an open, runnable version of the idea built from published pieces;
the sources are at the end. The value-function part was tested separately in
[`mingru-chat/valuerl.py`](../mingru-chat/README.md). On a tiny model it did not speed up learning, so it is not
used here.

## What "self-improve on anything" means here

The learner improves at a task when the task gives some feedback, of one of three kinds:

| feedback | what the world says after an attempt | example |
|---|---|---|
| `verify` | right or wrong | unit tests, a calculator, a game score, a user's thumbs up |
| `reveal` | right or wrong, plus the right answer | a teacher, a user correcting it |
| `none` | nothing | the model grades itself by checking whether its own attempts agree |

Any task can be plugged in without touching the code:

```bash
python learner.py stream --tasks my_dataset.jsonl my_env.py --families my_task --out runs/mine
```

- A `.jsonl` file is a dataset. Each line is `{"task", "question", "answer"}`, optionally with `"labels"` and
  `"split"`.
- A `.py` file is an environment: `TASKS = {name: fn(rng, level) -> (question, answer)}`, with an optional
  checker of your own. See [`examples/my_tasks.py`](examples/my_tasks.py).

Honest limits:

- From right/wrong feedback alone (`verify`), it can only improve on tasks it already gets right sometimes.
- A task it never gets right needs the answer shown (`reveal`). This is the cold-start problem of all RL.
- It is a 135M-parameter model running on 4 CPU cores. It learns rules, formats, made-up facts and real text
  classification. It cannot learn what needs far more capacity, such as maths word problems.

## How one round of learning works

The code is `Learner.update` in [`learner.py`](learner.py).

1. **Attempt.** For each of 16 problems, the model samples 4 answers. Episodic memory puts the most similar
   problems it has already solved in front of the question, as worked examples. This is fast learning that works
   on the very next problem.
2. **Feedback.** Each attempt is graded by `verify`, `reveal` or `none`. With `none`, the majority answer counts
   as right when enough attempts agree (TTRL).
3. **Update.** One small step on a LoRA adapter (about 5M trainable weights, roughly 4% of the model). The step
   combines:
   - a policy gradient on its own attempts (GRPO-style advantage);
   - supervised learning on revealed answers;
   - **consolidation**: solved problems trained *without* the worked examples, so knowledge moves from memory into
     the weights. This is the slow learning of Complementary Learning Systems, and "sleep" in recent papers.
   - **replay** of solved problems from earlier tasks;
   - **anchors**: the base model's own answers to everyday prompts, so general ability doesn't drift.
4. **Curriculum.** Each task has a difficulty level from 1 to 5. The level goes up when the model succeeds more
   than 80% of the time and down when it succeeds less than 20% of the time.

Every run measures three scores:

- accuracy on held-out problems it never practised;
- retention of earlier tasks, plus drift of general ability;
- cost (attempts, tokens and minutes).

## Results

### 1. Twenty new tasks, one after another (interim: 11 of 20 done at 11:20 UTC; the run is still going)

The model learns each task in turn, from attempts and feedback only. After each task it is tested on all 25 tasks
with held-out questions (16 per task, so one question = 6 points). "before" is the plain base model.

| task | before | right after learning it | at the end (weights only) | at the end (+ memory) |
|---|---|---|---|---|
| add | 81 | 94 | 94 | - |
| reverse | 0 | 0 | 0 | - |
| vocab | 0 | 69 | 69 | - |
| parity | 56 | 100 | 100 | - |
| initials | 0 | 0 | 0 | - |
| max | 44 | 19 | 0 | - |
| zorb | 0 | 12 | 0 | - |
| sort_letters | 0 | 0 | 0 | - |
| compare | 44 | 50 | 44 | - |
| no_vowels | 0 | 31 | 19 | - |
| mul | 50 | 100 | 100 | - |
| **mean of 11** | **25** | **43** | **39** | **-** |

So far: the mean over the tasks learned goes from 25% to 43% right after learning each one. The things it learns
are new rules (a made-up vocabulary 0 → 69%) and skills it was weak at (even/odd 56 → 100%, multiplication
50 → 100%). Most of it is kept (39% now), but similar tasks interfere: the made-up "zorb" rule (a zorb b = 2a+b)
was lost when it learned multiplication. Letter-level tasks (reverse, initials, sort letters) stay at 0: the model
reads text in multi-letter chunks. One task got worse: "largest number in a list" (44 → 19 → 0). With worked
examples from memory in front, its practice score reached ~80%, but that did not carry over to answering
without them.

RESULTS_MAIN_FINAL

RESULTS_REAL

RESULTS_L2L

RESULTS_TEACH

RESULTS_LABELFREE

RESULTS_ABLATIONS

RESULTS_EXPLORE

### Getting the balance between learning and not forgetting took three tries

Each step of learning has two jobs: learn the new lesson, and rehearse old skills. Below is the same stream of
tasks (addition, then reversing words, then a made-up vocabulary) run three ways. Scores are % correct on held-out
questions, from the weights alone.

| after learning add → reverse → vocab | vocab (new) | addition (old) | even/odd (old, never practised) | drift |
|---|---|---|---|---|
| v1: one average over everything, replay includes revealed answers (also 2 inner steps, no KL) | 19 | 81 | **0** (from 56) | 0.140 |
| v2: rehearse only what it solved itself; new and old get equal weight | 12 | 100 | 56 | 0.066 |
| v3: new lessons get 2/3 of the weight; practise until it has it (here: 12 updates on vocab instead of 10/8) | **69** | 94 | 56 | 0.050 |

- **v1 failed** because it rehearsed answers it had been shown for a task it never learned (reversing words). Those
  answers had very high loss, so they took most of each (clipped) update. Learning was slow, and skills it had never
  practised fell apart.
- **v2** fixed the forgetting, but gave new lessons too little weight to learn quickly.
- v3 also practised vocab longer, so part of its gain comes from more practice, not only from the weighting.
- **v3** is what is used everywhere else in this README.


## Files

| file | what |
|---|---|
| `learner.py` | the learner, plus experiments: `stream` (tasks one after another), `l2l` (learning to learn) and `practice` (it chooses what to practise) |
| `tasks.py` | 25 task families with held-out test questions; plug-in loading for `.jsonl` and `.py` tasks |
| `teach.py` | chat with it, correct it, and it learns on the spot |
| `fetch_real.py` | downloads the real datasets (AG News, dair-ai/emotion, SST-2) as plug-in tasks |
| `summarize.py` | turns a run log into the tables above |
| `run_queue.sh` | the follow-up experiments, in order |
| `examples/` | an example plug-in environment and the teaching demo script |

## Sources

- Sutskever on generalisation, continual learning and value functions:
  [Dwarkesh Patel interview, Nov 2025](https://www.dwarkesh.com/p/ilya-sutskever-2), with a
  [summary](https://thezvi.substack.com/p/on-dwarkesh-patels-second-interview).
- On-policy RL forgets less than SFT, and forgetting tracks KL to the base model:
  [RL's Razor, Shenfeld et al. 2025](https://arxiv.org/abs/2509.04259).
- Replay of old experience prevents forgetting without task labels:
  [Rolnick et al. 2019](https://arxiv.org/abs/1811.11682).
- Learning with no labels from majority vote: [TTRL, Zuo et al. 2025](https://arxiv.org/abs/2504.16084).
  Majority vote can also lock onto wrong answers: [arXiv 2605.19444](https://arxiv.org/pdf/2605.19444).
- A model that writes its own updates: [SEAL, Zweiger et al. 2025](https://arxiv.org/abs/2506.10943).
- Self-proposed tasks, checked by a code executor:
  [Absolute Zero, Zhao et al. 2025](https://arxiv.org/abs/2505.03335).
- Consolidating fast memory into weights (sleep):
  [Behrouz et al., Language Models Need Sleep](https://arxiv.org/abs/2606.03979).
- Base model: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
