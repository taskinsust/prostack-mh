"""Text-pair and tokenizer interface; only a synthetic tokenizer is implemented."""
from dataclasses import dataclass
import hashlib
import html
import re
from typing import Protocol
import unicodedata

from .config import ContractError, ContractConfig


@dataclass(frozen=True)
class TextPair:
    title: str
    body: str


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise ContractError("Text fields must be strings")
    value = html.unescape(unicodedata.normalize("NFKC", text))
    value = re.sub(r"<[^>]*>", " ", value)
    value = re.sub(r"\b(?:https?://|www\.)\S+", "[URL]", value, flags=re.I)
    value = re.sub(r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", value)
    value = re.sub(r"(?<!\w)(?:/?u/|@)[\w-]+", "[HANDLE]", value, flags=re.I)
    return " ".join(value.split())


def prepare_pair(pair: TextPair) -> TextPair:
    if type(pair) is not TextPair or not isinstance(pair.title, str) or not isinstance(pair.body, str):
        raise ContractError("A text pair is required")
    if len(pair.title) > 1000 or len(pair.body) > 20000:
        raise ContractError("Input length limit exceeded")
    result = TextPair(clean_text(pair.title), clean_text(pair.body))
    if not (result.title or result.body):
        raise ContractError("No usable synthetic text")
    return result


@dataclass(frozen=True)
class EncodedPair:
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    field_ids: tuple[int, ...]  # 0 title, 1 body, -1 special/pad
    truncated: bool

    def validate(self, max_length: int):
        n = len(self.input_ids)
        if not (0 < n <= max_length and n == len(self.attention_mask) == len(self.field_ids)):
            raise ContractError("Invalid encoded pair shape")
        if any(type(x) is not int or x < 0 for x in self.input_ids):
            raise ContractError("Invalid token ID")
        if any(x not in (0, 1) for x in self.attention_mask) or any(x not in (-1, 0, 1) for x in self.field_ids):
            raise ContractError("Invalid mask/field mapping")
        if any(m == 0 and f != -1 for m, f in zip(self.attention_mask, self.field_ids)):
            raise ContractError("Padding cannot map to a text field")


class TokenizerPort(Protocol):
    def encode(self, pair: TextPair, config: ContractConfig) -> EncodedPair: ...


class SyntheticTokenizer:
    """Deterministic toy tokens for interface tests, NOT real BPE or HF tokens."""
    @staticmethod
    def _ids(text: str) -> list[int]:
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return [4 + int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "big") % 50000 for t in tokens]

    def encode(self, pair: TextPair, config: ContractConfig) -> EncodedPair:
        if type(config) is not ContractConfig:
            raise ContractError("Synthetic configuration required")
        normalized = prepare_pair(pair)
        left, right = self._ids(normalized.title), self._ids(normalized.body)
        truncated = len(left) + len(right) + 4 > config.max_length
        while len(left) + len(right) + 4 > config.max_length:
            (left if len(left) > len(right) else right).pop()
        ids = tuple([0] + left + [2, 2] + right + [2])
        fields = tuple([-1] + [0] * len(left) + [-1, -1] + [1] * len(right) + [-1])
        result = EncodedPair(ids, (1,) * len(ids), fields, truncated)
        result.validate(config.max_length)
        return result
