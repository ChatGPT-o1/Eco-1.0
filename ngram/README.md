# ngram — byte-level n-gram predictor for code (no neural network, no dependencies)

A next-byte predictor built from counts alone: interpolated **modified Kneser-Ney** smoothing (Chen & Goodman),
the strongest classical n-gram method. It is the non-neural baseline for the LLM experiments in this repo.

- **Byte-level**, so there is no tokenizer and no out-of-vocabulary problem. Quality is reported as
  **bits per UTF-8 byte**, the same metric as `model-surgery/evaluate.py`, so the numbers compare directly.
- **Pure Python standard library.** Runs on any machine; memory is the limit, not compute.
- Documents are separated by a NUL byte, so the model learns where files start.

## Quick start

```bash
# data: the code split from model-surgery (see model-surgery/fetch_data.py)
python -I ngram.py train    --data msdata/count_code.jsonl --order 8 --max-bytes 32000000 --out runs/code8.pkl
python -I ngram.py eval     --model runs/code8.pkl --data msdata/heldout_code.jsonl
python -I ngram.py generate --model runs/code8.pkl --prompt "def fib(n):" --bytes 200 --temp 0.7
python -I selftest.py       # mechanics checks, a few seconds, no data needed
python -I serve.py --model runs/code8.pkl   # web page at http://127.0.0.1:8000
```

`serve.py` binds to `127.0.0.1` only, so it is reachable only from the machine it runs on. Run it on the computer
whose browser you use: the page cannot reach a server running in someone else's container.

`--data` accepts `.jsonl` files (field `text`), plain files, or directories (files ending in `--ext`, default `.py`),
so it also runs on any local code, e.g. `--data /usr/local/lib/python3.13 --ext .py`.

## In the browser (no server)

`web/` is the same model as a page that runs entirely in the browser. `web/worker.js` ports `ngram.py`'s maths to
JavaScript; tested in Chromium, it gives the same bits per byte as Python (to 12 decimals) and the same greedy
output. Build its corpus (2 MB of Python standard-library source, PSF License) and open it with any static server:

```bash
python3 -I web/build_corpus.py
python3 -m http.server 8000 --bind 127.0.0.1 -d web    # then open http://127.0.0.1:8000
```

The page counts the corpus when it opens (under a second in Chromium), then continues your text as you type,
shows the odds for the next character and the bits per byte of what you typed.

## Results

Held-out: `heldout_code.jsonl` from `model-surgery/fetch_data.py`: 288 files, 360 KB, from repos
not used for counting. Training text: the first N bytes of `count_code.jsonl`.

| Order (context bytes) | Training bytes | Distinct n-grams at top order | Held-out bits/byte |
|---|---|---|---|
| 3 | 8 MB | 145 K | 3.426 |
| 4 | 8 MB | 490 K | 2.798 |
| 5 | 8 MB | 979 K | 2.491 |
| 6 | 8 MB | 1.51 M | 2.362 |
| 8 | 8 MB | not recorded | 2.246 |
| 6 | 32 MB | not recorded | 2.201 |
| 8 | 32 MB | 8.0 M (22.5 M across all orders) | **2.064** |

Measured on a 4-core CPU with 16 GB RAM. Training the order-8, 32 MB model took 120 s and peaked at **9.2 GB RSS**,
about 400 bytes per distinct n-gram across all orders. Evaluation takes about 2 s. Memory is what limits
the order and the amount of training data.

## Coda 0: combined predictor (`coda0.py`)

Coda 0 combines the strongest ideas from existing open-source n-gram work for code, reimplemented here
(no code copied; the projects were studied for their methods):

| Component | Idea from | What it adds |
|---|---|---|
| Global Kneser-Ney n-gram (order 8) | Chen & Goodman; KenLM, SRILM | Exact memory of the training corpus |
| File cache (order 8, absolute discounting) | Tu et al. 2014; SLP-Core; CACHECA | Code reuses its own names; predicts them after first use |
| Long matches (hashed 12/16/24/32-byte contexts) | infini-gram; PPM | Recall of long repeated passages beyond order 8 |
| Code-aware contexts: column/indent (byte above), identifier words, string/comment/bracket state | paq8px; cmix | Structure of code that plain byte contexts miss |
| Learned gate (6.5K params, answer-free inputs) | SLP-Core's confidence-weighted mixing | Trusts each component where it is confident |

All of it is our own code; the projects were studied for their methods.

Held-out code (288 files cut to 1,500 characters, 360 KB), global model counted on 8 MB, gate trained on 1 MB
the model never counted:

| Model | Bits/byte | Change |
|---|---|---|
| Global n-gram alone | 2.2457 | — |
| + learned mixer over its orders | 2.1900 | −2.5% |
| + code-aware contexts | 2.0945 | −6.7% |
| + file cache | 1.5425 | −31.3% |
| Cache + 12/24-byte matches (first Coda 0) | 1.4754 | −34.3% |
| + 16/32-byte matches | 1.4737 | −34.4% |
| + code-aware contexts | 1.4526 | −35.3% |
| **Coda 0, all components** | **1.4495** | **−35.5%** |

Reference, same files (`ppmd_bench.py`): PPMd order 8 scores 3.06 bits/byte on each file alone and 1.92 when
primed with 2 MB of training code. PPMd saw 2 MB of training text where Coda 0's global model saw 8 MB.

Checks: every component's distribution sums to 1 over all 256 bytes; the cache only sees earlier bytes of the
same file. Control: with a fixed 75/25 mix, the file's own cache gives 1.81 bits/byte, while another file's cache
gives 2.43 (worse than none), so the gain comes from the file itself. The held-out files are only 1,500 characters,
so longer files should gain more from the cache. Coda 0 scores text; it does not yet generate.

## Neural add-ons (measured)

On the order-6, 8 MB n-gram (2.3617 alone): 10K mixer (`mix10k.py`) 2.3334; 1K looped transformer (`looped.py`)
2.3218 with 1 loop, 2.3239 with 4 loops (looping did not help). Network alone (`netonly.py`, 1.5K params, 4 MB):
4.706 bits/byte; n-gram initialisation speeds up early training but plain training catches up by the end.

## Limits (read before using the numbers)

- **Memory-bound.** The whole model is in RAM as Python dicts. Scaling the 32 MB run linearly to the full
  585 MB shard would need on the order of 160 GB, so the full dataset would need a suffix-array or disk-backed index.
- **Scoring is not generation.** The bits/byte numbers are real, but the generated text is not usable code.
  Greedy decoding (`--temp 0`) gets stuck in runs of indentation spaces within a few bytes, because a context
  of spaces is most often followed by more spaces. Sampling (`--temp 0.7`) gives locally plausible identifiers
  and keywords, but nothing coherent over more than a line or two. Modified KN backs off to shorter contexts,
  so it cannot compose new structure the way a neural model can.
- **Not a predictor of working code.** Bits/byte measures surprise, not correctness (the model-surgery README
  makes the same point about HumanEval).
- These numbers are a baseline for comparison, not a result about LLMs.

## Files

| File | What |
|---|---|
| `ngram.py` | The model (`train`, `NGramModel.prob` / `distribution` / `score` / `generate`) and the CLI |
| `selftest.py` | Checks that distributions sum to 1, `prob()` matches `distribution()`, save/load round trips, and generation runs |
| `web/` | In-browser version: `index.html`, `worker.js` (the model), `build_corpus.py` (makes `corpus.txt`) |
| `serve.py` | Local web page: type a prompt, get a continuation. Standard library only; one generation at a time |

Model files are pickles, so only load ones you trained yourself.
