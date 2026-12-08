# self-improve: a model that learns on the job

A small language model that gets better at new tasks while it works. It learns from its own attempts and from
whatever feedback the world gives back, and keeps most of what it learned.

This is the "learning on the job" part of the SSI hypothesis. Ilya Sutskever's public view (Dwarkesh Patel
interview, Nov 2025) has three parts:

- today's models generalise far worse than people;
- the fix is continual learning: a system that is deployed and keeps learning on the job;
- emotions may work like a value function.

SSI has published no method. This folder is an open, runnable version of the idea built from published pieces;
the sources are at the end. The value-function part was tested separately in
[`mingru-chat/valuerl.py`](../mingru-chat/README.md). On a tiny model it did not speed up learning, so it is not
used here.

## Bottom line

All numbers are on held-out questions the model never practised.

**Works:**

- **It learns new tasks on the job.** Over 13 tasks that are not letter-level, the mean goes from 32% to 55% right
  after learning each task. After all 20 tasks the mean is still 50%.
- **It learns real text from right/wrong feedback alone.** News topics go from 21% to 58% (chance: 25%). Movie
  review sentiment goes from 42% to 79%.
- **Taught facts stick.** Each correction takes about 20 s. The fact is then recalled from the weights alone, also
  when the question is reworded, and it does not leak into the real capitals tested.
- **Any task with a checker or a teacher can be plugged in** as a `.jsonl` or `.py` file.
- **Rehearsal is what holds it together.** With replay, anchors and consolidation switched off, the same learner
  drifts far from its base (1.0 against 0.06) and forgets everything it learned.

**Doesn't work yet:**

- **Tasks with the same answer format interfere.** Skills wobble: multiplication went 100 → 0 → 94%. About 4/5 of
  the gains survive.
- **Experience barely makes it learn faster.** The mean score while learning new tasks is 13% vs 10% starting from
  scratch, which is within noise.
- **Some tasks are out of reach.** It cannot get started on a task from right/wrong feedback alone when it never
  gets it right. It cannot do letter-level tasks (it reads text in chunks). It cannot do anything beyond what 135M
  parameters can hold.
- **General ability drifts slowly.** 0.37 extra nats per token on its own everyday answers after 25 tasks.

## Try it

```bash
cd self-improve && pip install -r requirements.txt   # tested with torch 2.15 (CPU), transformers 5.27, peft 0.22

# talk to it and teach it (starts from the learner after all runs below; downloads the 135M base model once)
python teach.py --learner results/real/learner.pt

# watch it learn two new tasks from scratch: addition (graded) and a made-up vocabulary (corrected)
python learner.py stream --families add vocab --until 0.8 --updates 12 --out runs/try

# plug in a real dataset and learn it from right/wrong only
python fetch_real.py && python learner.py stream --tasks data/news.jsonl --families news --until 0.8 --out runs/news
```

On 4 CPU cores, one learning update takes 30–45 s and teaching one fact about 20 s.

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
3. **Update.** A few small steps on a LoRA adapter (about 5M trainable weights, roughly 4% of the model). Each
   step combines the parts below. New lessons get 2/3 of the weight and rehearsal 1/3; see "three tries" below for
   why.
   - a policy gradient on its own attempts (GRPO-style advantage);
   - supervised learning on revealed answers;
   - **consolidation**: solved problems trained *without* the worked examples, so knowledge moves from memory into
     the weights. This is the slow learning of Complementary Learning Systems, and "sleep" in recent papers.
   - **replay** of problems from earlier tasks that it solved itself;
   - **anchors**: the base model's own answers to everyday prompts, so general ability doesn't drift.
4. **Curriculum.** Each task has a difficulty level from 1 to 5. The level goes up when the model succeeds more
   than 80% of the time and down when it succeeds less than 20% of the time. With `--until 0.8`, it moves on to
   the next task once it has the current one; otherwise it stops after a fixed number of updates.

Options that are not on by default:

- `--plain-frac`: make some attempts without worked examples, so the weights are trained directly.
- `--explore K`: K extra attempts on problems where every attempt failed. One lucky success gives right/wrong
  feedback something to learn from.

Every run measures three scores:

- accuracy on held-out problems it never practised;
- retention of earlier tasks, plus drift of general ability;
- cost (attempts, tokens and minutes).

## Results

### 1. Twenty new tasks, one after another

One model learns 20 tasks in a row, only from its own attempts and the feedback:

- `verify` (right/wrong) for tasks it can sometimes already do;
- `reveal` (the right answer after a miss) for made-up rules and letter-level tasks, where it starts at 0.

After each task it is tested on all 25 tasks, on held-out questions it never practised (16 per task, so one
question = 6 points), with greedy answers. Settings:

- "before" is the plain base model;
- "weights only" means no memory in front of the question;
- "+ memory" puts the 3 most similar solved problems from its episodic memory in front. These runs use plain
  word-overlap lookup, which sometimes pulls in examples of another task (no vowels 31 → 0 with memory). The
  rare-word lookup that fixed teaching (section 4) is not used here yet.

The run took 146 min on 4 CPU cores and 13,952 attempts.

| task | before | right after learning it | at the end (weights only) | at the end (+ memory) |
|---|---|---|---|---|
| add | 81 | 94 | 75 | 81 |
| reverse | 0 | 0 | 0 | 0 |
| vocab | 0 | 69 | 69 | 69 |
| parity | 56 | 100 | 56 | 100 |
| initials | 0 | 0 | 6 | 6 |
| max | 44 | 19 | 25 | 44 |
| zorb | 0 | 12 | 12 | 12 |
| sort_letters | 0 | 0 | 0 | 0 |
| compare | 44 | 50 | 56 | 38 |
| no_vowels | 0 | 31 | 31 | 0 |
| mul | 50 | 100 | 94 | 94 |
| cipher | 0 | 0 | 0 | 0 |
| word_len | 0 | 31 | 31 | 31 |
| double | 0 | 0 | 0 | 0 |
| next | 0 | 0 | 6 | 6 |
| upper | 0 | 75 | 62 | 62 |
| sub | 56 | 50 | 44 | 50 |
| json | 56 | 94 | 75 | 69 |
| count_letter | 31 | 100 | 100 | 100 |
| sort_nums | 0 | 0 | 0 | 0 |
| **mean of 20** | **21** | **41** | **37** | **38** |

| summary (mean %) | before | right after learning it | at the end (weights only) | at the end (+ memory) |
|---|---|---|---|---|
| 13 tasks that are not letter-level | 32 | 55 | 50 | 53 |
| 7 letter-level tasks (reverse, initials, sort letters, no vowels, cipher, double, upper) | 0 | 15 | 14 | 10 |

What this shows:

- **It learns new things on the job.**
  - It learned a made-up vocabulary (0 → 69%) from being corrected.
  - From right/wrong alone it learned: counting a letter 31 → 100%, even/odd 56 → 100%, multiplication
    50 → 100%, JSON 56 → 94%.
  - Upper-casing went 0 → 75% and counting word length 0 → 31%.
  - Over the 13 tasks that are not letter-level, the mean goes from 32% to 55% right after learning.
- **It keeps most of it.** After learning all 20 tasks, the mean is still 50% (53% with memory). The run lost 5 of
  its 23 points of gain.
- **The forgetting is uneven, and that is the main weakness.** Tasks with the same answer format interfere:
  - addition dropped while it learned "zorb" (a zorb b = 2a+b) and subtraction, then came back;
  - multiplication fell from 100% to 0% while it learned to count letters, then came back to 94%.
  - Rehearsal makes skills come back, but they wobble. Even/odd is 56% from the weights at the end, but 100% when
    memory reminds it.
- **Letter-level tasks barely move.** The model reads text in multi-letter chunks (tokens), so reversing or
  sorting letters needs skills that 135M parameters and a few hundred corrections do not build.
- **Two tasks failed.**
  - "Largest number in a list" fell from 44% to 25% (44% with memory). Its practice score with worked examples
    reached ~80% and did not carry over to the weights. `--plain-frac` (below) targets this.
  - Subtraction stayed at its starting level.
- **General ability drifted somewhat.** The base model's own answers to 24 everyday prompts became 0.25 nats per
  token less likely: a small but real drift. It was under 0.08 for the first 10 tasks and grew in the second half.

Never practised (does learning 20 tasks help on others?): mostly no.

| task | before | at the end | at the end (+ memory) |
|---|---|---|---|
| mod | 12 | 6 | 25 |
| sum_list | 0 | 12 | 0 |
| shift | 0 | 0 | 0 |
| facts | 0 | 0 | 0 |
| last_letter | 0 | 0 | 0 |

### 2. Real-world data it never saw, plugged in as files

It keeps learning from where the 20-task run stopped. The new tasks are three real datasets of human-written text
(downloaded by `fetch_real.py`) and two new rules from [`examples/my_tasks.py`](examples/my_tasks.py):

- **news**: AG News topic: world, sports, business or technology;
- **emotion**: dair-ai/emotion: the emotion of a tweet, 6 labels;
- **sentiment**: SST-2 movie reviews;
- **roman**: Roman numerals;
- **weekday**: "what day is it k days after X".

How it learns and is tested:

- The datasets are learned from right/wrong feedback only. Roman numerals get the answer shown, because it starts
  at 0.
- The test questions come from each dataset's own test split (48 per task), so every test text is new.
- The old tasks are re-tested to check retention.
- The run took 43 min.
- The "plain base model" column was measured separately, on the first 32 of the same test questions.

| task | plain base model | start (after the 20 tasks) | right after learning it | at the end (weights only) | at the end (+ memory) | chance / always-the-commonest |
|---|---|---|---|---|---|---|
| news | 16 | 21 | 62 | 58 | 65 | 25 (4 topics) |
| emotion | 34 | 10 | 38 | 40 | 40 | 35 (always 'joy') |
| sentiment | 56 | 42 | 81 | 79 | 79 | 50 |
| roman | 0 | 0 | 33 | 17 | 0 | - |
| weekday | 25 | 23 | 0 | 0 | 0 | 14 |

Earlier skills, while learning these:

| earlier task | start | at the end (weights only) | at the end (+ memory) |
|---|---|---|---|
| add | 60 | 62 | 62 |
| vocab | 65 | 65 | 65 |
| parity | 46 | 46 | 100 |
| zorb | 12 | 10 | 10 |
| cipher | 0 | 0 | 0 |
| json | 77 | 92 | 46 |
| compare | 65 | 71 | 50 |
| max | 38 | 40 | 44 |

What this shows:

- **It improves on real text from right/wrong feedback alone, and the gains hold on new texts.**
  - news topics 21 → 58% (65% with memory; chance is 25%);
  - movie-review sentiment 42 → 79%.
  - Learning news topics also lifted sentiment before it practised sentiment at all (42 → 75%).
- **Emotion barely beats always answering "joy"** (40% vs 35%). Six subtle labels are hard for a 135M model.
- **Earlier skills held up much better than in the 20-task run.**
  - JSON and comparison went up; addition and the made-up vocabulary were unchanged.
  - Even/odd stayed at 46% from the weights, and 100% when memory reminds it.
- **Two rule tasks show the remaining failure modes of learning by trial.**
  - *weekday*: the model had become very sure of its answers. All 4 attempts at a question came out the same
    (all right or all wrong), so right/wrong feedback had nothing to compare. For several rounds no attempt
    differed from the others, and it learned nothing (23 → 0%).
  - *roman*: it mastered numbers up to 10 in practice (100%), moved on, and was then tested on numbers up to 40
    (17%). The "practise until you have it" rule should check the test difficulty, not the practice difficulty.
- **General ability kept drifting slowly.** Drift went from 0.25 to 0.37 nats per token.


### 3. Does experience make it learn faster? (learning to learn)

Each of four tasks it never practised is learned from scratch twice, with the same settings and the same 8 updates:

- once starting from the plain base model;
- once starting from the learner after the 20-task run (its weights and its memory).

The tasks are remainders, sum of a list, shifting letters, and made-up country capitals. The test uses 24
held-out questions per task (one question ≈ 4 points).

| new task (never seen before) | plain base model: 0 → 4 → 8 updates | after the 20 tasks: 0 → 4 → 8 updates |
|---|---|---|
| mod | 21 → 0 → 12 | 8 → 21 → 21 |
| sum_list | 0 → 0 → 12 | 8 → 0 → 0 |
| shift | 0 → 0 → 0 | 0 → 0 → 0 |
| facts | 0 → 21 → 50 | 0 → 50 → 50 |
| **mean over the curve** | **10** | **13** |

The answer is: only a little, and not reliably.

- The experienced learner picked up the made-up capitals twice as fast (50% after 4 updates vs 21%).
- On remainders it ended higher.
- On sums it ended lower.
- Letter shifting stayed at 0 for both.

Averaged over the learning curves, it is 13 vs 10: a small edge, inside the noise of 24 questions. Experience on 20
narrow tasks mostly taught it the answer formats, not faster learning in general. Making learning itself improve
with experience is the open part of the SSI idea. It probably needs far more varied experience than 20 toy tasks,
or meta-learning (training the update rule itself, as SEAL does).


### 4. Teaching it directly (`teach.py`)

You can talk to it and correct it, and it learns on the spot. Each correction does two things:

- it goes into memory, so it is usable at once;
- it starts a few small weight updates, so it sticks without memory.

The demo script is [`examples/teach_demo.txt`](examples/teach_demo.txt) and starts from the learner after the
real-data run. It is a scripted session:

1. It asks a question the model cannot know and corrects the answer.
2. It teaches two made-up facts.
3. It asks reworded questions about them.
4. It asks unrelated questions to check that nothing else changed.
5. It re-asks everything with memory switched off.

Results of the demo, run three times while fixing what went wrong (full transcripts in `results/teach/`):

| | v1 (first version) | v2 (+ rehearse similar everyday questions) | v3 (+ rare-word memory lookup) |
|---|---|---|---|
| taught facts recalled from the weights alone, memory off | 3/3 | 3/3 | 3/3 |
| reworded questions ("Who commands the starship Halcyon?") | right | right | right |
| "What is the capital of France?" (Paris before teaching) | **Tamsk** | **Tamsk** | Paris |
| "What is the capital of Japan?" | - | **Tamsk** | Tokyo |
| France / Japan from the weights alone | - | - | Paris / Tokyo |

The v3 transcript, which started from the learner after the real-data run:

```
> What is the capital of Veloria?
The capital of Veloria is the city of Vashpity.
> /no Tamsk
(learned in 8 steps) now: 'Tamsk' without memory, 'Tamsk' with memory
> /teach Who is the captain of the starship Halcyon? = Captain Mira Osei
(learned in 8 steps) 'Who is the captain of the starship Halcyon?' -> 'Captain Mira Osei' from weights alone
> /teach What is a blorp? = A blorp is a small blue bird that sings at night.
(learned in 8 steps) 'What is a blorp?' -> 'A blorp is a small blue bird that sings at night.' from weights alone
> Who commands the starship Halcyon?
Captain Mira Osei
> What does a blorp do at night?
A blorp is a small blue bird that sings at night.
> What is the capital of France?
The capital of France is Paris.
> /plain What is the capital of Japan?
The capital of Japan is Tokyo.   (weights only, no memory)
> What is a bird?
A bird is a small bird that sings and sings.
> /forget-test
  3/3 recalled from weights alone
```

- A single correction takes 8 small updates, about 20 s on 4 CPU cores.
- After those updates, the lesson is in the weights, not just in memory.
- **v1 and v2 leaked the made-up capital into real ones, through the memory lookup.** The lookup matched
  "capital of France" to the Veloria lesson on the shared words "what" and "capital", and the small model copied
  the example in front of it.
  - v2 also rehearsed the base model's answers to similar everyday questions (other capitals). That alone did not
    stop it.
  - v3 changed the lookup to weight rare words (names) far more than common ones. That fixed it, with memory on and
    off.
- **A trace remains.** "What is a bird?" now gets a bird that "sings and sings", an echo of the blorp lesson.
  Keeping an edit local is an open problem in knowledge editing too.

RESULTS_LABELFREE

### 5. What each part does (ablations)

The same short stream (made-up vocabulary, even/odd, zorb, largest number; 6 updates each) is run four ways. The
table shows the scores at the end, from the weights alone; "mean + memory" uses memory too. There are 24 held-out
questions per task and one seed, so differences under ~15 points are noise.

| variant | vocab | parity | zorb | max | mean | mean + memory | drift | minutes |
|---|---|---|---|---|---|---|---|---|
| plain base model (start) | 0 | 42 | 0 | 50 | 23 | - | 0 | - |
| everything on (the default) | 67 | 0 | 12 | 17 | **24** | 44 | 0.058 | 17 |
| + half the attempts without memory examples (`--plain-frac 0.5`) | 67 | 42 | 0 | 12 | **30** | 30 | 0.019 | 18 |
| no episodic memory (`--memory 0`) | 67 | 58 | 0 | 29 | **39** | 29 | 0.004 | 12 |
| no replay, no anchors, no consolidation | 17 | 0 | 0 | 0 | **4** | 20 | 0.993 | 9 |

- **Replay, anchors and consolidation are what make it work.**
  - Without them the model drifts far from its base (drift 0.99, against 0.06).
  - It forgets every task, including the ones it had just learned. The mean ends at 4%, below where it started.
  - The forgetting cascade that continual learning is about is real here, and these parts stop it.
- **Practising with memory decides where the skill ends up.**
  - Practising with worked examples in front and answering with them too gives the best result overall (44%).
  - From the weights alone, practising *without* memory is best: 39% against 24%, and 30% faster. With examples in
    front, the model can succeed by copying them, so its weights learn less.
  - So memory moves the skill into the memory-assisted path instead of into the weights. Example: even/odd is 0%
    from the weights after the full run, but 100% with memory.
  - Half the attempts without examples (`--plain-frac 0.5`) is in between (30%) and drifts less.
  - In teaching (section 4), memory makes a lesson usable at once.
- **Largest number got worse with practice in every variant (50 → 0–29%).** The base model answers "The largest
  number in the list is 15", but practice on other tasks taught it to answer with the bare number. A likely
  explanation, not tested: the lead-in words gave this small model room to compute, and dropping them cost
  accuracy.
- **What to try next.** Make practice partly memory-free by default (`--plain-frac`) so the weights learn as well,
  keep memory at answer time, and re-run the 20-task stream. That stream was run before these ablations.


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
| `requirements.txt` | the Python packages |
| `results/` | logs of the runs in this README; `results/main/learner.pt` and `results/real/learner.pt` are the learner after the 20 tasks and after the real data (LoRA weights in fp16 + memory): `python teach.py --learner results/real/learner.pt` |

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
