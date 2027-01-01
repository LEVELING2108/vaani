"""Checks that the numbers in an answer really come from the passages."""

import re
from collections.abc import Sequence

from backend.rag_service.retrieval.models import Chunk

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")


def unsupported_numbers(answer: str, chunks: Sequence[Chunk], question: str = "") -> list[str]:
    """Numbers in the answer that are in none of the passages, nor in the question.

    Citations are not counted.
    """
    answer = re.sub(r"\[\d+\]", " ", answer)
    known = set(_numbers(question))
    for chunk in chunks:
        known.update(_numbers(chunk.search_text))
        # the date may be written as 5 March 2026 or 05/03/2026
        day, month, year = f"{chunk.published:%d %m %Y}".split()
        known.update((day, month, year, day.lstrip("0"), month.lstrip("0")))
    return sorted(set(_numbers(answer)) - known)


def _numbers(text: str) -> list[str]:
    return [match.replace(",", "") for match in NUMBER.findall(text.translate(TO_ASCII))]
