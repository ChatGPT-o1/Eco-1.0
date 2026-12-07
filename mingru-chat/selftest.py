"""Mechanics checks on a randomly initialised model (no data needed, a few seconds).

1. Training path == generation path: logits from one parallel pass over a sequence match logits from
   feeding it in chunks (carrying the state) and from feeding it one token at a time.
2. The log-space scan stays finite over a long sequence, and gradients are finite.
3. Parameter counts of the presets.
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import PRESETS, Config, build  # noqa: E402


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


def main():
    torch.manual_seed(0)
    ok = True
    cfg = Config(vocab_size=512, dim=64, n_layers=3)
    model = build(cfg).eval()
    # Make the gates and convs non-trivial so the test means something.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    T = 97
    idx = torch.randint(0, cfg.vocab_size, (2, T))
    with torch.no_grad():
        full, _ = model(idx)

        state, parts = None, []
        for a, b in [(0, 1), (1, 40), (40, 41), (41, 97)]:
            lg, state = model(idx[:, a:b], state)
            parts.append(lg)
        chunked = torch.cat(parts, 1)

        state, steps = None, []
        for t in range(T):
            lg, state = model(idx[:, t:t + 1], state)
            steps.append(lg)
        stepped = torch.cat(steps, 1)

        last, _ = model(idx, last_only=True)

    ok &= check("parallel == chunked with carried state", torch.allclose(full, chunked, atol=1e-4, rtol=1e-4),
                f"max diff {(full - chunked).abs().max():.2e}")
    ok &= check("parallel == token-by-token recurrence", torch.allclose(full, stepped, atol=1e-4, rtol=1e-4),
                f"max diff {(full - stepped).abs().max():.2e}")
    ok &= check("last_only matches", torch.allclose(full[:, -1:], last, atol=1e-5))

    model.train()
    long_idx = torch.randint(0, cfg.vocab_size, (2, 4096))
    logits, _ = model(long_idx)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), long_idx.roll(-1, 1).reshape(-1))
    loss.backward()
    grads_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    ok &= check("4096-token sequence: finite loss and gradients", bool(torch.isfinite(loss)) and grads_ok,
                f"loss {loss.item():.3f} (uniform would be {torch.log(torch.tensor(512.)):.3f})")

    for name, p in PRESETS.items():
        n = build(Config(vocab_size=8192, **p)).num_params()
        print(f"      preset {name:6s} {p}: {n / 1e6:.1f}M params")

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
