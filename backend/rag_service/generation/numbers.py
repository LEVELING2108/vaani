"""Checks that the numbers in an answer really come from the passages."""

import re
from collections.abc import Sequence

from backend.rag_service.retrieval.models import Chunk

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")


def unsupported_numbers(answer: str, chunks: Sequence[Chunk]) -> list[str]:
    """Numbers in the answer that appear in none of the passages. Citations are not counted."""
    answer = re.sub(r"\[\d+\]", " ", answer)
    known = {number for chunk in chunks for number in _numbers(chunk.search_text)}
    return sorted(set(_numbers(answer)) - known)


def _numbers(text: str) -> list[str]:
    return [match.replace(",", "") for match in NUMBER.findall(text.translate(TO_ASCII))]
