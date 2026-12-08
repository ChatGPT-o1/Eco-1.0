"""minGRU language model.

minGRU comes from "Were RNNs All We Needed?" (Feng et al., 2024). Its gate and candidate depend only on
the current input, never on the previous hidden state:

    z_t  = sigmoid(W_z x_t)
    h~_t = g(W_h x_t)                     g keeps values positive (needed for the log-space scan)
    h_t  = (1 - z_t) * h_{t-1} + z_t * h~_t

Because nothing inside the recurrence depends on h_{t-1} except a multiply-add, a whole sequence can be
computed at once with a parallel scan (Heinsen's log-space version), which is how training works. When
generating, the same layer runs one token at a time with a fixed-size state, so every token costs the same
however long the conversation gets.

Each block is:   x = x + W_o minGRU(conv(norm(x)))      token mixing (recurrent)
                 x = x + MLP(norm(x))                   per-token channel mixing
The short causal depthwise convolution (default width 4) gives each layer cheap access to the last few
tokens; it also keeps only a fixed-size buffer when generating.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    arch: str = "mingru"      # "mingru", "kuramoto" (kuramoto.py) or "hybrid" (hybrid.py)
    vocab_size: int = 8192
    dim: int = 384
    n_layers: int = 6
    expansion: float = 1.5    # minGRU hidden size = dim * expansion
    mlp_mult: float = 2.0     # MLP hidden size = dim * mlp_mult (SwiGLU, so 3 matrices)
    conv_width: int = 4       # 0 disables the causal conv
    dropout: float = 0.0
    # hybrid.py only
    attn_every: int = 4       # every attn_every-th block is sliding-window attention
    window: int = 256         # attention window (tokens)
    mem_buckets: int = 16381  # rows per n-gram memory table (0 disables the memory)
    mem_dim: int = 32         # width of each memory table
    copy_orders: int = 3      # n-gram copy head looks up the last 1..copy_orders tokens (0 disables it)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    # name: (dim, n_layers)          approximate parameter counts with an 8192-token vocabulary
    "tiny": dict(dim=256, n_layers=4),   # ~4.9M
    "small": dict(dim=384, n_layers=6),  # ~12.5M
    "base": dict(dim=512, n_layers=8),   # ~26M
    "large": dict(dim=768, n_layers=12), # ~81M
}


# --------------------------------------------------------------------------------------------------
# Scan helpers


def g(x: torch.Tensor) -> torch.Tensor:
    """Positive activation from the paper: x + 0.5 for x >= 0, sigmoid(x) below."""
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def log_g(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))


def parallel_scan_log(log_coeffs: torch.Tensor, log_values: torch.Tensor) -> torch.Tensor:
    """h_t = a_t * h_{t-1} + b_t for all t at once, given log a and log b (Heinsen 2023).

    log_coeffs and log_values have the same shape (B, T, D). If log_values[:, 0] holds log h_0, pass
    log_coeffs[:, 0] = 0 for it (see MinGRU.forward).
    """
    a_star = log_coeffs.cumsum(dim=1)
    log_h = a_star + (log_values - a_star).logcumsumexp(dim=1)
    return log_h.exp()


# --------------------------------------------------------------------------------------------------
# Layers


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalDepthwiseConv(nn.Module):
    """Depthwise 1D conv over time that only looks backwards. State = the last (width - 1) inputs."""

    def __init__(self, dim: int, width: int):
        super().__init__()
        self.width = width
        self.weight = nn.Parameter(torch.zeros(dim, width))
        with torch.no_grad():
            self.weight[:, -1] = 1.0  # start as identity
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, buf: torch.Tensor | None):
        # x: (B, T, D); buf: (B, width-1, D) or None (treated as zeros)
        B, T, D = x.shape
        if buf is None:
            buf = x.new_zeros(B, self.width - 1, D)
        xx = torch.cat([buf, x], dim=1)                       # (B, T + w - 1, D)
        new_buf = xx[:, -(self.width - 1):]
        if T == 1:
            y = (xx * self.weight.t().unsqueeze(0)).sum(1, keepdim=True)
        else:
            y = F.conv1d(xx.transpose(1, 2), self.weight.unsqueeze(1), groups=D).transpose(1, 2)
        return y + self.bias, new_buf


class MinGRU(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.to_gate_hidden = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor | None):
        # x: (B, T, D); h_prev: (B, 1, inner) or None
        # The scan runs in float32 even under bf16 autocast: cumulative sums of logs lose too much in bf16.
        gate, hidden = self.to_gate_hidden(x).float().chunk(2, dim=-1)
        if x.shape[1] == 1:
            # Recurrent step: plain arithmetic, no scan.
            z = torch.sigmoid(gate)
            h_tilde = g(hidden)
            h = z * h_tilde if h_prev is None else torch.lerp(h_prev, h_tilde, z)
        else:
            log_coeffs = -F.softplus(gate)                 # log(1 - z)
            log_values = -F.softplus(-gate) + log_g(hidden)  # log(z * h~)
            if h_prev is not None:
                log_values = torch.cat([h_prev.clamp_min(1e-30).log(), log_values], dim=1)
                log_coeffs = F.pad(log_coeffs, (0, 0, 1, 0))
            h = parallel_scan_log(log_coeffs, log_values)[:, -x.shape[1]:]
        return self.to_out(h), h[:, -1:]


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_in = nn.Linear(dim, hidden * 2, bias=False)
        self.w_out = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        inner = int(cfg.dim * cfg.expansion)
        self.norm1 = RMSNorm(cfg.dim)
        self.conv = CausalDepthwiseConv(cfg.dim, cfg.conv_width) if cfg.conv_width > 1 else None
        self.rnn = MinGRU(cfg.dim, inner)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg.dim, int(cfg.dim * cfg.mlp_mult))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, state):
        h_prev, conv_buf = state if state is not None else (None, None)
        y = self.norm1(x)
        if self.conv is not None:
            y, conv_buf = self.conv(y, conv_buf)
        y, h = self.rnn(y, h_prev)
        x = x + self.drop(y)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x, (h, conv_buf)


class MinGRULM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied
        self.apply(self._init)
        # Scale residual output projections down with depth (GPT-2 style).
        for name, p in self.named_parameters():
            if name.endswith("to_out.weight") or name.endswith("w_out.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, state: list | None = None, last_only: bool = False,
                return_hidden: bool = False):
        """idx: (B, T) token ids. state: list per layer from a previous call, or None to start fresh.

        Returns (logits, new_state). With last_only=True only the final position's logits are computed,
        which is what generation needs after a prefill. With return_hidden=True it returns (hidden, new_state):
        the final normalised hidden states, without computing the logits (logits = self.head(hidden)). valuerl.py
        uses this to put a value head on them and to compute log-probs a few positions at a time.
        """
        x = self.embed(idx)
        new_state = []
        for i, block in enumerate(self.blocks):
            x, s = block(x, None if state is None else state[i])
            new_state.append(s)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        if return_hidden:
            return x, new_state
        return self.head(x), new_state


def build(cfg: Config | dict) -> nn.Module:
    if isinstance(cfg, dict):
        cfg = Config(**cfg)
    if cfg.arch == "kuramoto":
        from kuramoto import KuramotoLM
        return KuramotoLM(cfg)
    if cfg.arch == "hybrid":
        from hybrid import HybridLM
        return HybridLM(cfg)
    return MinGRULM(cfg)


def load_checkpoint(path: str, device: str = "cpu") -> tuple[MinGRULM, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build(ckpt["config"])
    sd = {k: v.float() for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=False)  # head.weight is tied to embed.weight
    if hasattr(model, "head") and hasattr(model, "embed"):
        model.head.weight = model.embed.weight
    return model.to(device).eval(), ckpt
