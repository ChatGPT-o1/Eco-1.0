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

    # Kuramoto attention (kuramoto.py): same cache-consistency test, plus the paper's Lemma 2.
    kcfg = Config(arch="kuramoto", vocab_size=512, dim=32, n_layers=3, mlp_mult=2.0)
    km = build(kcfg).eval()
    with torch.no_grad():
        kfull, _ = km(idx)
        state, parts = None, []
        for a, b in [(0, 1), (1, 40), (40, 41), (41, 97)]:
            lg, state = km(idx[:, a:b], state)
            parts.append(lg)
        kchunk = torch.cat(parts, 1)
        state, steps = None, []
        for t in range(T):
            lg, state = km(idx[:, t:t + 1], state)
            steps.append(lg)
        kstep = torch.cat(steps, 1)
    ok &= check("kuramoto: parallel == chunked with KV cache", torch.allclose(kfull, kchunk, atol=1e-3),
                f"max diff {(kfull - kchunk).abs().max():.2e}")
    ok &= check("kuramoto: parallel == token-by-token", torch.allclose(kfull, kstep, atol=1e-3),
                f"max diff {(kfull - kstep).abs().max():.2e}")
    th = torch.rand(5, 7) * 6.28 - 3.14
    A = torch.softmax(torch.randn(5, 5).masked_fill(torch.ones(5, 5).triu(1).bool(), -1e9), -1)
    C, Sn = A @ th.cos(), A @ th.sin()
    fast = -th.sin() * C + th.cos() * Sn
    brute = (A[:, :, None] * torch.sin(th[None, :, :] - th[:, None, :])).sum(1)
    ok &= check("kuramoto: tangent step == sum_u A sin(theta_u - theta_t) (Lemma 2)",
                torch.allclose(fast, brute, atol=1e-5), f"max diff {(fast - brute).abs().max():.2e}")
    km.train()
    lg, _ = km(long_idx[:, :1024])
    l2 = torch.nn.functional.cross_entropy(lg.reshape(-1, 512), long_idx[:, 1:1025].reshape(-1))
    l2.backward()
    ok &= check("kuramoto: finite loss and gradients", bool(torch.isfinite(l2)) and
                all(torch.isfinite(p.grad).all() for p in km.parameters() if p.grad is not None),
                f"loss {l2.item():.3f}")
    print(f"      kuramoto k=256 x 4 layers, mlp 2.5: "
          f"{build(Config(arch='kuramoto', vocab_size=8192, dim=256, n_layers=4, mlp_mult=2.5)).num_params() / 1e6:.2f}M params")

    # Hybrid (hybrid.py): same consistency test with a window shorter than the sequence, so the sliding
    # window, the memory hashes across chunk boundaries and the copy head's history are all exercised.
    from hybrid import copy_ids
    hcfg = Config(arch="hybrid", vocab_size=512, dim=64, n_layers=4, attn_every=2, window=16,
                  mem_buckets=101, mem_dim=8, copy_orders=3)
    hm = build(hcfg).eval()
    with torch.no_grad():
        for p in hm.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        rep = torch.randint(0, 20, (2, T))  # small alphabet, so n-grams repeat and the copy head fires
        hfull, _ = hm(rep)
        state, parts = None, []
        for a, b in [(0, 1), (1, 40), (40, 41), (41, 97)]:
            lg, state = hm(rep[:, a:b], state)
            parts.append(lg)
        hchunk = torch.cat(parts, 1)
        state, steps = None, []
        for t in range(T):
            lg, state = hm(rep[:, t:t + 1], state)
            steps.append(lg)
        hstep = torch.cat(steps, 1)
    ok &= check("hybrid: parallel == chunked with carried state", torch.allclose(hfull, hchunk, atol=1e-4),
                f"max diff {(hfull - hchunk).abs().max():.2e}")
    ok &= check("hybrid: parallel == token-by-token", torch.allclose(hfull, hstep, atol=1e-4),
                f"max diff {(hfull - hstep).abs().max():.2e}")
    # "7 8 9 5 7 8": at the last 8, the last 1 and 2 tokens ("8", "7 8") were last followed by 9; "5 7 8" is new.
    ids = copy_ids(torch.tensor([[7, 8, 9, 5, 7, 8]]), [([], [{}, {}, {}])], 3)
    ok &= check("hybrid: copy head finds what followed the last n tokens", ids[0, -1].tolist() == [9, 9, -1],
                str(ids[0, -1].tolist()))
    hm.train()
    lg, _ = hm(long_idx[:, :1024])
    l3 = torch.nn.functional.cross_entropy(lg.reshape(-1, 512), long_idx[:, 1:1025].reshape(-1))
    l3.backward()
    ok &= check("hybrid: finite loss and gradients", bool(torch.isfinite(l3)) and
                all(torch.isfinite(p.grad).all() for p in hm.parameters() if p.grad is not None),
                f"loss {l3.item():.3f}")
    print(f"      hybrid 192 x 6: "
          f"{build(Config(arch='hybrid', vocab_size=8192, dim=192, n_layers=6)).num_params() / 1e6:.2f}M params")

    for name, p in PRESETS.items():
        n = build(Config(vocab_size=8192, **p)).num_params()
        print(f"      preset {name:6s} {p}: {n / 1e6:.1f}M params")

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
