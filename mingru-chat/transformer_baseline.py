"""A plain Transformer of the same width, depth and size as the minGRU model, for speed comparisons.

Same embedding, RMSNorm, SwiGLU MLP and tied output layer; only the token mixer differs: causal multi-head
self-attention with rotary position embeddings and a KV cache (4·dim² parameters per layer vs minGRU's
4.5·dim², so the two models are within a few percent in size). It exposes the same forward(idx, state,
last_only) interface, where the state is the KV cache, so bench.py can time both the same way.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Config, RMSNorm, SwiGLU


def rope(x: torch.Tensor, pos0: int) -> torch.Tensor:
    # x: (B, H, T, hd)
    hd = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    t = torch.arange(pos0, pos0 + x.shape[2], dtype=torch.float32)
    ang = torch.outer(t, inv)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.h = n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        pos0 = 0 if cache is None else cache[2]
        q, k = rope(q, pos0), rope(k, pos0)
        if torch.is_grad_enabled():  # training: no cache
            new_cache = None
        else:
            # Pre-allocated KV cache that grows by doubling, as inference engines do (no copy per token).
            kb, vb, n = cache if cache is not None else (None, None, 0)
            if kb is None or n + T > kb.shape[2]:
                cap = max(256, n + T, 2 * (kb.shape[2] if kb is not None else 0))
                nk, nv = k.new_empty(B, self.h, cap, k.shape[-1]), v.new_empty(B, self.h, cap, v.shape[-1])
                if kb is not None:
                    nk[:, :, :n], nv[:, :, :n] = kb[:, :, :n], vb[:, :, :n]
                kb, vb = nk, nv
            kb[:, :, n:n + T], vb[:, :, n:n + T] = k, v
            new_cache = (kb, vb, n + T)
            k, v = kb[:, :, :n + T], vb[:, :, :n + T]
        if T == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        elif cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # a chunk after cached tokens: query i sees every cached key and the chunk up to itself
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, D)), new_cache


class Block(nn.Module):
    def __init__(self, cfg: Config, n_heads: int):
        super().__init__()
        self.norm1, self.attn = RMSNorm(cfg.dim), Attention(cfg.dim, n_heads)
        self.norm2, self.mlp = RMSNorm(cfg.dim), SwiGLU(cfg.dim, int(cfg.dim * cfg.mlp_mult))

    def forward(self, x, cache):
        y, cache = self.attn(self.norm1(x), cache)
        x = x + y
        return x + self.mlp(self.norm2(x)), cache


class TransformerLM(nn.Module):
    def __init__(self, cfg: Config, n_heads: int | None = None):
        super().__init__()
        n_heads = n_heads or max(1, cfg.dim // 64)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, n_heads) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, state=None, last_only: bool = False):
        x = self.embed(idx)
        new = []
        for i, b in enumerate(self.blocks):
            x, c = b(x, None if state is None else state[i])
            new.append(c)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        return self.head(x), new


def state_bytes(state) -> int:
    """Memory held between tokens: KV cache for the Transformer, hidden state + conv buffer for minGRU."""
    total = 0
    for layer in state:
        if layer is None:
            continue
        if len(layer) == 3 and isinstance(layer[2], int):  # (k_buf, v_buf, used length)
            kb, _, n = layer
            total += 2 * kb[:, :, :n].numel() * kb.element_size()
        else:
            total += sum(t.numel() * t.element_size() for t in layer if t is not None)
    return total
