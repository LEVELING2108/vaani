"""Cleans the model's text while it is still arriving."""

from collections.abc import AsyncIterator

from backend.rag_service.generation.citations import normalise_citations
from backend.rag_service.generation.prompts import NO_ANSWER

LONGEST_CITATION = 24


async def clean_stream(pieces: AsyncIterator[str], passages: int) -> AsyncIterator[str]:
    """Yield text that is safe to show. Yields nothing at all if the model found no answer.

    Text is held back in two cases: at the start, while it could still be NO_ANSWER, and from
    an opening bracket until the citation is complete.
    """
    held = ""
    started = False
    async for piece in pieces:
        held += piece
        if not started:
            start = held.lstrip()
            if NO_ANSWER.startswith(start) or start.startswith(NO_ANSWER):
                continue
            held, started = start, True

        ready, held = _split_open_citation(held)
        if ready:
            yield normalise_citations(ready, passages)

    if held and (started or not held.strip().startswith(NO_ANSWER)):
        rest = normalise_citations(held, passages)
        if rest.strip():
            yield rest


def _split_open_citation(text: str) -> tuple[str, str]:
    """Split before a bracket that has not closed yet."""
    start = max(text.rfind("["), text.rfind("【"))
    if start == -1 or len(text) - start > LONGEST_CITATION:
        return text, ""
    if any(mark in text[start:] for mark in "]】"):
        return text, ""
    return text[:start], text[start:]
