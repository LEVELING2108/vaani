"""Finds the [1] style citations in an answer and links them to their documents."""

import re
from collections.abc import Sequence
from datetime import date

from pydantic import BaseModel, ConfigDict

from backend.rag_service.retrieval.models import Chunk

# some models write 【1】, 【1†L3】 or [1, 2] instead of [1]
CITATION = re.compile(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?\s*[\]】]")


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int
    title: str
    source_url: str
    published: date
    first_page: int
    last_page: int
    text: str
    # true when some numbers on the page could not be checked against the PDF
    has_unchecked_numbers: bool


def normalise_citations(text: str, passages: int) -> str:
    """Write every citation as [1], and drop numbers that do not match a passage."""

    def rewrite(match: re.Match[str]) -> str:
        numbers = [int(number) for number in re.findall(r"\d+", match.group(1))]
        return "".join(f"[{number}]" for number in numbers if 1 <= number <= passages)

    return CITATION.sub(rewrite, text)


def cited_sources(text: str, chunks: Sequence[Chunk]) -> list[Citation]:
    """The passages an answer cites, in order of their number. Expects normalised text."""
    numbers = sorted({int(number) for number in re.findall(r"\[(\d+)\]", text)})
    return [
        Citation(
            number=number,
            title=chunk.title,
            source_url=chunk.source_url,
            published=chunk.published,
            first_page=chunk.first_page,
            last_page=chunk.last_page,
            text=chunk.text,
            has_unchecked_numbers=chunk.numbers_to_review > 0,
        )
        for number in numbers
        if 1 <= number <= len(chunks)
        for chunk in [chunks[number - 1]]
    ]
