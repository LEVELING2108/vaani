"""Turns text into BM25 keyword vectors for Qdrant.

A document vector holds the term frequency part of BM25. Qdrant multiplies in the rarity
of each word (IDF) at search time, so a query vector is just 1 for each of its words.
"""

import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass

K1 = 1.2
B = 0.75

# \w does not match Hindi and Marathi vowel signs, so the Devanagari block is added by hand.
# Without it, किसान would be split into क, स and न. The danda (U+0964, U+0965) stays out.
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097f]+")
SPELLING_VARIANTS = str.maketrans(
    {
        "\u093c": None,  # nukta: क़ and क are both used
        "\u0901": "\u0902",  # chandrabindu and anusvara: गाँव and गांव
        "\u200c": None,
        "\u200d": None,
        **dict(zip("०१२३४५६७८९", "0123456789", strict=True)),
    }
)
# IDF normally makes common words harmless. Most documents here are Hindi or Marathi, so
# English words such as "the" look rare and would pull in any English page.
ENGLISH_COMMON_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "given",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "many",
        "much",
        "my",
        "need",
        "needed",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "they",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]  # noqa: SIM905
)


@dataclass(frozen=True)
class KeywordVector:
    indices: list[int]
    values: list[float]


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFD", text).translate(SPELLING_VARIANTS)
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 6,000 and 6000 are the same number
    return [word for word in WORD.findall(text) if word not in ENGLISH_COMMON_WORDS]


def document_vector(tokens: list[str], average_length: float) -> KeywordVector:
    length_norm = K1 * (1 - B + B * len(tokens) / average_length)
    weights: dict[int, float] = {}
    for word, count in Counter(tokens).items():
        weights[_index(word)] = count * (K1 + 1) / (count + length_norm)
    return KeywordVector(list(weights), list(weights.values()))


def query_vector(text: str) -> KeywordVector:
    indices = sorted({_index(word) for word in tokenize(text)})
    return KeywordVector(indices, [1.0] * len(indices))


def _index(word: str) -> int:
    """A fixed number for each word, so no vocabulary file is needed."""
    return zlib.crc32(word.encode("utf-8"))
