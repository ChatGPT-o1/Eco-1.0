"""Chat format and tokenizer helpers shared by every script.

A conversation is laid out as

    <|bos|><|user|>Hi<|end|><|assistant|>Hello! How can I help?<|end|><|user|>...<|end|><|assistant|>...<|end|>

A system message, if any, goes first as <|system|>...<|end|>. The model stops a reply when it writes <|end|>.
"""

from __future__ import annotations

from tokenizers import Tokenizer

BOS, SYSTEM, USER, ASSISTANT, END = "<|bos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"
SPECIAL_TOKENS = [BOS, SYSTEM, USER, ASSISTANT, END]
ROLE_TOKEN = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}


class ChatTokenizer:
    def __init__(self, path: str):
        self.tok = Tokenizer.from_file(path)
        self.ids = {t: self.tok.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in self.ids.items() if i is None]
        if missing:
            raise ValueError(f"tokenizer {path} lacks special tokens {missing}")
        self.bos, self.end = self.ids[BOS], self.ids[END]
        self.vocab_size = self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def encode_turn(self, role: str, content: str) -> list[int]:
        return [self.ids[ROLE_TOKEN[role]]] + self.encode(content) + [self.end]

    def encode_conversation(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """Token ids and a mask that is 1 on tokens the assistant wrote (its text and its <|end|>)."""
        ids, mask = [self.bos], [0]
        for m in messages:
            turn = self.encode_turn(m["role"], m["content"])
            ids += turn
            is_asst = 1 if m["role"] == "assistant" else 0
            mask += [0] + [is_asst] * (len(turn) - 1)  # role token is given, not predicted
        return ids, mask

    def reply_prefix(self, role_content: list[tuple[str, str]]) -> list[int]:
        """Ids to feed before generating the next assistant reply (no <|bos|>)."""
        ids = []
        for role, content in role_content:
            ids += self.encode_turn(role, content)
        return ids + [self.ids[ASSISTANT]]
