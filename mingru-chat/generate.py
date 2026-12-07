"""Load a trained checkpoint and hold a conversation with a running recurrent state.

The whole conversation lives in the model's fixed-size state, so a new message only costs its own tokens:
the history is never re-read, and memory use is the same at turn 1 and turn 1000.
"""

from __future__ import annotations

import os
import platform
import sys
import warnings

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatformat import ChatTokenizer  # noqa: E402
from model import load_checkpoint  # noqa: E402


def quantize_int8(model: nn.Module) -> nn.Module:
    """Dynamic int8 quantization of every Linear layer (weights int8, activations quantized on the fly)."""
    engines = torch.backends.quantized.supported_engines
    if platform.machine().lower() in ("arm64", "aarch64") and "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.ao.quantization is deprecated in favour of torchao, still works
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def sample(logits: torch.Tensor, recent: list[int], temperature: float, top_k: int, top_p: float,
           repetition_penalty: float) -> int:
    logits = logits.float().clone()
    if repetition_penalty != 1.0 and recent:
        idx = torch.tensor(sorted(set(recent)))
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = -float("inf")
    probs = torch.softmax(logits, -1)
    if top_p < 1.0:
        sp, si = probs.sort(descending=True)
        cut = sp.cumsum(0) - sp > top_p
        sp[cut] = 0
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
    return int(torch.multinomial(probs / probs.sum(), 1))


class ChatSession:
    def __init__(self, ckpt_dir_or_file: str, int8: bool = False, threads: int = 0, seed: int | None = None):
        path = ckpt_dir_or_file
        if os.path.isdir(path):
            path = os.path.join(path, "best.pt") if os.path.exists(os.path.join(path, "best.pt")) \
                else os.path.join(path, "last.pt")
        if threads:
            torch.set_num_threads(threads)
        if seed is not None:
            torch.manual_seed(seed)
        self.model, self.ckpt = load_checkpoint(path)
        self.n_params = self.model.num_params()
        if int8:
            self.model = quantize_int8(self.model)
        self.tok = ChatTokenizer(os.path.join(os.path.dirname(path), "tokenizer.json"))
        self.reset()

    def reset(self, system: str | None = None):
        self.state = None
        self.tokens_seen = 0
        first = [self.tok.bos]
        if system:
            first += self.tok.encode_turn("system", system)
        self._feed(first)

    @torch.inference_mode()
    def _feed(self, ids: list[int]) -> torch.Tensor:
        """Run ids through the model (in parallel), update the state, return logits for the next token."""
        logits, self.state = self.model(torch.tensor([ids]), self.state, last_only=True)
        self.tokens_seen += len(ids)
        return logits[0, -1]

    @torch.inference_mode()
    def reply(self, user_text: str, max_new_tokens: int = 300, temperature: float = 0.7, top_k: int = 50,
              top_p: float = 0.9, repetition_penalty: float = 1.15, stream=None) -> str:
        logits = self._feed(self.tok.reply_prefix([("user", user_text)]))
        out: list[int] = []
        printed = ""
        for _ in range(max_new_tokens):
            nxt = sample(logits, out[-64:], temperature, top_k, top_p, repetition_penalty)
            if nxt == self.tok.end:
                break
            out.append(nxt)
            logits = self._feed([nxt])
            if stream is not None:
                text = self.tok.decode(out)
                if not text.endswith("�"):  # wait for complete UTF-8 characters
                    stream(text[len(printed):])
                    printed = text
        # Close the turn so the state matches the training format, whether or not the model stopped itself.
        self._feed([self.tok.end])
        text = self.tok.decode(out)
        if stream is not None and len(text) > len(printed):
            stream(text[len(printed):])
        return text
