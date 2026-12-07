"""Kuramoto Attention language model (experimental).

Implements "Kuramoto Attention: Synchronizing Self-Attention on the Torus" (J. Nunley, arXiv 2606.11585,
June 2026). It is far from a normal Transformer:

  * Every token's state is k phase oscillators θ ∈ (−π, π]^k on a torus, not a vector in R^d.
  * Attention is a Kuramoto synchronisation step: each token's phases are pulled towards the weighted circular
    mean of the phases it attends to. Every coordinate keeps unit modulus, so there are no LayerNorms.
  * Logits come from how well the final phases line up with a learned phase prototype per vocabulary item.

One layer, with ψ(θ) = [cos θ, sin θ] and θ̃_t = θ_t + ω·t (rotary-style drift):

    g^q = ρ(W_q ψ(θ)),  g^k = ρ(W_k ψ(θ))          ρ = softplus, then divided by its mean over the k coords
    s[t,u] = τ/√k · Σ_j g^q[t,j] g^k[u,j] cos(θ̃[t,j] − θ̃[u,j])          (u ≤ t)
    A = softmax(s)
    G[t,j] = Σ_u A[t,u] e^{iθ[u,j]}                 circular mean of the attended phases
    a[t,j] = Im(e^{−iθ[t,j]} G[t,j]) = Σ_u A[t,u] sin(θ[u,j] − θ[t,j])     pull towards that mean
    θ ← wrap(θ + bound(v(θ) ⊙ a))                   v = signed linear readout of ψ(θ) ("value gate")
    θ ← wrap(θ + bound(SwiGLU(θ)))                  the FFN reads the raw angles

W_q, W_k, ω and τ are shared by all layers, as in the paper. The cos(θ̃_t − θ̃_u) score is an ordinary dot product
of Q = g^q ⊙ [cos θ̃, sin θ̃] and K = g^k ⊙ [cos θ̃, sin θ̃], so standard scaled-dot-product attention (and a KV
cache for chatting) can be used unchanged.

Readout: logit_v = s_out · mean_j cos(θ_j − φ[v,j]) + b_v.

The paper leaves several details unspecified. These are our choices:
  - Embedding phases are uniform in (−π, π], excluded from weight decay and trained at 10× the base learning rate
    (train.py: names containing "phase"); at the base rate they barely move in a short CPU run.
  - φ is tied to the input embedding phases, like tied embeddings, to save 8192·k parameters. b_v is a
    per-token bias.
  - bound(u) = u · r·tanh(‖u‖_rms / r) / ‖u‖_rms: it keeps the direction, is linear for small u, and its
    per-coordinate RMS saturates at a learned radius r (per layer, init 0.5 rad).
  - The value-gate bias starts at 1, so the synchronisation step is active from the start. τ starts at 1 and
    s_out at 2; both are learned in log space with a 10× learning rate.
  - ω_j = 10000^(−j/k) (geometric, RoPE-like). The SwiGLU hidden size is mlp_mult · k.
  - Single head, which is what the paper's main runs use.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TWO_PI = 2 * math.pi


def wrap(theta: torch.Tensor) -> torch.Tensor:
    """Map angles to (−π, π]. The gradient is 1 almost everywhere."""
    return torch.remainder(theta + math.pi, TWO_PI) - math.pi


def psi(theta: torch.Tensor) -> torch.Tensor:
    return torch.cat([theta.cos(), theta.sin()], dim=-1)


class Bound(nn.Module):
    """Norm-matched tanh bound with a learned radius (per-coordinate RMS, in radians)."""

    def __init__(self, init_radius: float = 0.5):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(math.log(math.expm1(init_radius))))  # softplus^-1

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        r = F.softplus(self.raw)
        n = u.float().pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
        return (u.float() * (r * torch.tanh(n / r) / n))


class Gates(nn.Module):
    """Shared metric gates: softplus, then mean-normalised over the k coordinates."""

    def __init__(self, k: int):
        super().__init__()
        self.q = nn.Linear(2 * k, k)
        self.k = nn.Linear(2 * k, k)

    @staticmethod
    def rho(x):
        g = F.softplus(x.float())
        return g / g.mean(-1, keepdim=True).clamp_min(1e-6)

    def forward(self, p):
        return self.rho(self.q(p)), self.rho(self.k(p))


class KuramotoLayer(nn.Module):
    def __init__(self, k: int, hidden: int, dropout: float):
        super().__init__()
        self.value_gate = nn.Linear(2 * k, k)
        nn.init.normal_(self.value_gate.weight, std=0.02)
        nn.init.constant_(self.value_gate.bias, 1.0)
        self.ffn_in = nn.Linear(k, 2 * hidden, bias=False)
        self.ffn_out = nn.Linear(hidden, k, bias=False)
        nn.init.normal_(self.ffn_in.weight, std=1 / math.sqrt(k))
        nn.init.normal_(self.ffn_out.weight, std=0.02)
        self.bound_att, self.bound_ffn = Bound(), Bound()
        self.drop = nn.Dropout(dropout)

    def forward(self, theta, gates: Gates, omega, tau, pos0: int, cache):
        B, T, k = theta.shape
        p = psi(theta)
        gq, gk = gates(p)
        t = torch.arange(pos0, pos0 + T, dtype=torch.float32, device=theta.device)
        tt = theta.float() + t[None, :, None] * omega                       # θ̃ = θ + ω·t
        rot = torch.cat([tt.cos(), tt.sin()], -1)
        scale = tau / math.sqrt(k)
        q = (torch.cat([gq, gq], -1) * rot * scale).unsqueeze(1)          # (B, 1, T, 2k)
        kk = (torch.cat([gk, gk], -1) * rot).unsqueeze(1)
        v = p.float().unsqueeze(1)                                          # [cos θ, sin θ]

        new_cache = None
        if not torch.is_grad_enabled():  # inference: KV cache that grows by doubling
            kb, vb, n = cache if cache is not None else (None, None, 0)
            if kb is None or n + T > kb.shape[2]:
                cap = max(256, n + T, 2 * (kb.shape[2] if kb is not None else 0))
                nk, nv = kk.new_empty(B, 1, cap, 2 * k), v.new_empty(B, 1, cap, 2 * k)
                if kb is not None:
                    nk[:, :, :n], nv[:, :, :n] = kb[:, :, :n], vb[:, :, :n]
                kb, vb = nk, nv
            kb[:, :, n:n + T], vb[:, :, n:n + T] = kk, v
            new_cache = (kb, vb, n + T)
            kk, v = kb[:, :, :n + T], vb[:, :, :n + T]

        S = kk.shape[2]
        if T == 1:
            res = F.scaled_dot_product_attention(q, kk, v, scale=1.0)
        elif S == T:
            res = F.scaled_dot_product_attention(q, kk, v, is_causal=True, scale=1.0)
        else:
            mask = torch.ones(T, S, dtype=torch.bool, device=theta.device).tril(diagonal=S - T)
            res = F.scaled_dot_product_attention(q, kk, v, attn_mask=mask, scale=1.0)
        C, Sn = res.squeeze(1).float().chunk(2, -1)                         # Re G, Im G
        a = -theta.sin() * C + theta.cos() * Sn                             # Σ_u A sin(θ_u − θ_t)
        theta = wrap(theta + self.drop(self.bound_att(self.value_gate(p).float() * a)))

        h1, h2 = self.ffn_in(theta).chunk(2, -1)
        theta = wrap(theta + self.drop(self.bound_ffn(self.ffn_out(F.silu(h1) * h2).float())))
        return theta, new_cache


class KuramotoLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        k = cfg.dim
        self.phase_embed = nn.Parameter(torch.empty(cfg.vocab_size, k).uniform_(-math.pi, math.pi))
        self.gates = Gates(k)
        self.omega = nn.Parameter(10000.0 ** (-torch.arange(k, dtype=torch.float32) / k))
        # Scalars that must move far (attention sharpness, readout confidence) are learned in log space and get
        # a 10x learning rate (train.py: names starting "fast_"), so they neither crawl nor dominate clipping.
        self.fast_log_tau = nn.Parameter(torch.tensor(0.0))
        self.layers = nn.ModuleList(KuramotoLayer(k, int(k * cfg.mlp_mult), cfg.dropout)
                                    for _ in range(cfg.n_layers))
        # logits = s_out · mean_j cos(θ_j − φ_vj): a token's own prototype starts at s_out = 2.
        self.fast_log_out_scale = nn.Parameter(torch.tensor(math.log(2.0)))
        self.out_bias = nn.Parameter(torch.zeros(cfg.vocab_size))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, state: list | None = None, last_only: bool = False):
        theta = self.phase_embed[idx]
        pos0 = 0 if state is None or state[0] is None else state[0][2]
        new_state = []
        for i, layer in enumerate(self.layers):
            theta, c = layer(theta, self.gates, self.omega, self.fast_log_tau.exp(), pos0,
                             None if state is None else state[i])
            new_state.append(c)
        if last_only:
            theta = theta[:, -1:]
        phi = self.phase_embed
        s = self.fast_log_out_scale.exp() / theta.shape[-1]
        logits = s * (theta.cos() @ phi.cos().t() + theta.sin() @ phi.sin().t()) + self.out_bias
        return logits, new_state
