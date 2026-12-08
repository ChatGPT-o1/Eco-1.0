"""Hybrid "super" architecture (experimental): minGRU + sliding-window attention + two kinds of n-gram signal.

Each piece covers a known weak spot of a small recurrent model on weak hardware:

  minGRU blocks             parallel training, fixed-size state while chatting (model.py)
  sliding-window attention  learned recall of anything in the last `window` tokens; its cache never grows past
                            the window. One attention block per `attn_every` blocks, as in Jamba / Samba-style
                            hybrids. It has no positional encoding: the minGRU blocks below it already encode
                            order.
  n-gram memory (Engram)    hashed embeddings of the last 2 and 3 tokens, looked up from tables that can be large
                            and live in RAM. A gate computed from the hidden state decides how much to add.
                            (DeepSeek, "Conditional Memory via Scalable Lookup", arXiv 2601.07372.)
  n-gram copy head          for n = 1..copy_orders: where did the last n tokens last occur in this sequence, and
                            what token came next? That token's embedding is added, gated by the hidden state.
                            It is a hard-wired induction head: exact copying, which fixed-state models are bad
                            at (Jelassi et al. 2024; Akyurek et al. 2024 hard-wire similar n-gram heads into
                            RNNs).

Chat state: the per-layer minGRU states, the attention cache (at most window - 1 keys), the last two tokens for
the memory hashes, and, for the copy head, the token history with one dict per order. The copy-head part is
updated in place.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Block, RMSNorm, SwiGLU

HASH_MULT = (506952113, 1000003, 2147483629)  # large odd multipliers for the n-gram hashes


class SlidingAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, window: int):
        super().__init__()
        self.h, self.window = n_heads, window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        S = k.shape[2]
        qpos = torch.arange(S - T, S, device=x.device)[:, None]
        kpos = torch.arange(S, device=x.device)[None, :]
        mask = (kpos <= qpos) & (qpos - kpos < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        keep = self.window - 1
        return self.to_out(y.transpose(1, 2).reshape(B, T, D)), (k[:, :, -keep:], v[:, :, -keep:])


class AttnBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = SlidingAttention(cfg.dim, max(1, cfg.dim // 64), cfg.window)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg.dim, int(cfg.dim * cfg.mlp_mult))

    def forward(self, x, cache):
        y, cache = self.attn(self.norm1(x), cache)
        x = x + y
        return x + self.mlp(self.norm2(x)), cache


class NgramMemory(nn.Module):
    """Engram-style memory: hash the last n tokens (n = 2, 3) into a learned table, project, gate, add."""

    orders = (2, 3)

    def __init__(self, dim: int, buckets: int, mdim: int):
        super().__init__()
        self.buckets = buckets
        self.tables = nn.ModuleList(nn.Embedding(buckets, mdim) for _ in self.orders)
        self.proj = nn.Linear(mdim * len(self.orders), dim, bias=False)
        self.norm = RMSNorm(dim)
        self.gate = nn.Linear(dim, 1)

    def forward(self, x, idx, prev):
        P, T = prev.shape[1], idx.shape[1]
        full = torch.cat([prev, idx], 1)
        mems = []
        for n, table in zip(self.orders, self.tables):
            h = torch.zeros_like(idx)
            for k in range(n):  # token t - k of each n-gram ending at position t
                h = h ^ (full[:, P - k:P - k + T] * HASH_MULT[k])
            mems.append(table(h % self.buckets))
        return torch.sigmoid(self.gate(self.norm(x))) * self.proj(torch.cat(mems, -1))


def copy_ids(idx: torch.Tensor, cstate: list, orders: int) -> torch.Tensor:
    """For each position and n = 1..orders: the token that followed the most recent earlier occurrence of the last
    n tokens, or -1. cstate holds (history, [dict per order]) per sequence and is updated in place."""
    B, T = idx.shape
    out = torch.full((B, T, orders), -1, dtype=torch.long)
    o = out.numpy()
    for b, row in enumerate(idx.tolist()):
        hist, tables = cstate[b]
        for t, tok in enumerate(row):
            hist.append(tok)
            i = len(hist) - 1
            for n in range(1, orders + 1):
                if i >= n:  # record: after these n tokens came tok
                    tables[n - 1][tuple(hist[i - n:i])] = tok
                if i + 1 >= n:  # look up what followed the last n tokens (ending at tok) last time
                    nxt = tables[n - 1].get(tuple(hist[i - n + 1:i + 1]))
                    if nxt is not None:
                        o[b, t, n - 1] = nxt
    return out


class NgramCopy(nn.Module):
    def __init__(self, dim: int, orders: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.gate = nn.Linear(dim, orders)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, ids, embed: nn.Embedding):
        found = (ids >= 0).unsqueeze(-1)
        e = embed(ids.clamp_min(0)) * found                     # (B, T, orders, dim)
        g = torch.sigmoid(self.gate(self.norm(x))).unsqueeze(-1)
        return self.to_out((g * e).sum(2))


class HybridLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(AttnBlock(cfg) if i % cfg.attn_every == cfg.attn_every - 1 else Block(cfg)
                                    for i in range(cfg.n_layers))
        self.memory = NgramMemory(cfg.dim, cfg.mem_buckets, cfg.mem_dim) if cfg.mem_buckets else None
        self.copy = NgramCopy(cfg.dim, cfg.copy_orders) if cfg.copy_orders else None
        self.mem_after, self.copy_after = 0, max(0, cfg.n_layers - 2)
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("to_out.weight") or name.endswith("w_out.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, state=None, last_only=False, return_hidden=False):
        B, T = idx.shape
        if state is None:
            state = dict(layers=[None] * len(self.blocks),
                         prev=torch.full((B, 2), self.cfg.vocab_size, dtype=torch.long, device=idx.device),
                         copy=[([], [{} for _ in range(self.cfg.copy_orders)]) for _ in range(B)])
        cids = copy_ids(idx.cpu(), state["copy"], self.cfg.copy_orders).to(idx.device) if self.copy else None
        x = self.embed(idx)
        new_layers = []
        for i, block in enumerate(self.blocks):
            x, s = block(x, state["layers"][i])
            new_layers.append(s)
            if self.memory is not None and i == self.mem_after:
                x = x + self.memory(x, idx, state["prev"])
            if self.copy is not None and i == self.copy_after:
                x = x + self.copy(x, cids, self.embed)
        new_state = dict(layers=new_layers, prev=torch.cat([state["prev"], idx], 1)[:, -2:], copy=state["copy"])
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        if return_hidden:
            return x, new_state
        return self.head(x), new_state
