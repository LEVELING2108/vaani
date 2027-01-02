"""Splits a document into overlapping chunks that end at sentence boundaries."""

import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from backend.rag_service.retrieval.models import Chunk
from ingestion.index.documents import Document

MAX_TOKENS = 450
OVERLAP_TOKENS = 60
PIECE_TOKENS = 120
PIECE_STEP_WORDS = 8
CHUNK_NAMESPACE = uuid.UUID("6f1c1d0e-6a53-4c0b-9d0b-3f0b7f1f5a11")

# after a danda, question or exclamation mark, or a full stop followed by a space
SENTENCE_END = re.compile(r"(?<=[।॥?!])\s+|(?<=\.)\s+")
CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class Piece:
    text: str
    page: int
    tokens: int


def chunk_document(
    document: Document,
    count_tokens: CountTokens,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    to_review = {page.number: page.numbers_to_review for page in document.pages}
    chunks: list[Chunk] = []
    current: list[Piece] = []

    for piece in _pieces(document, count_tokens, max_tokens):
        if current and _tokens(current) + piece.tokens > max_tokens:
            chunks.append(_build(document, current, len(chunks), to_review))
            current = _tail(current, min(overlap_tokens, max_tokens - piece.tokens))
        current.append(piece)
    if current:
        chunks.append(_build(document, current, len(chunks), to_review))
    return chunks


def split_for_search(text: str, count_tokens: CountTokens, max_tokens: int) -> list[str]:
    """Short overlapping parts of a chunk, each of which gets its own vector.

    One vector for a whole chunk mixes several rules, and the one that was asked about gets
    lost, most of all when the question is in another language.
    """
    words = text.split()
    groups = [
        " ".join(words[start : start + PIECE_STEP_WORDS])
        for start in range(0, len(words), PIECE_STEP_WORDS)
    ]
    sizes = [count_tokens(group) for group in groups]
    parts: list[str] = []
    start = 0
    while start < len(groups):
        end = start + 1
        while end < len(groups) and sum(sizes[start : end + 1]) <= max_tokens:
            end += 1
        parts.append(" ".join(groups[start:end]))
        if end == len(groups):
            break
        # a quarter is repeated, so a rule on the border is whole in one of the two
        start = max(start + 1, end - max(1, (end - start) // 4))
    return parts


def _pieces(document: Document, count_tokens: CountTokens, max_tokens: int) -> Iterator[Piece]:
    """Sentences, or smaller parts when a sentence alone is too long, as in tables."""
    for page in document.pages:
        for sentence in SENTENCE_END.split(page.text):
            for part in _fit(sentence, count_tokens, max_tokens):
                yield Piece(part, page.number, count_tokens(part))


def _fit(text: str, count_tokens: CountTokens, max_tokens: int) -> Iterator[str]:
    text = text.strip()
    if not text:
        return
    if count_tokens(text) <= max_tokens:
        yield text
        return
    separator = "\n" if "\n" in text else " "
    parts = text.split(separator)
    if len(parts) == 1:
        middle = len(text) // 2
        parts, separator = [text[:middle], text[middle:]], ""
    half = len(parts) // 2
    yield from _fit(separator.join(parts[:half]), count_tokens, max_tokens)
    yield from _fit(separator.join(parts[half:]), count_tokens, max_tokens)


def _tail(pieces: list[Piece], budget: int) -> list[Piece]:
    """The last whole pieces that fit in the budget, repeated at the start of the next chunk."""
    tail: list[Piece] = []
    for piece in reversed(pieces):
        if _tokens(tail) + piece.tokens > budget:
            break
        tail.insert(0, piece)
    return tail


def _tokens(pieces: list[Piece]) -> int:
    return sum(piece.tokens for piece in pieces)


def _build(
    document: Document, pieces: list[Piece], position: int, to_review: dict[int, int]
) -> Chunk:
    text = " ".join(piece.text for piece in pieces)
    pages = {piece.page for piece in pieces}
    content = f"{document.id}\n{position}\n{document.scheme}\n{document.title}\n{text}"
    return Chunk(
        # the same content always gets the same id, so unchanged chunks are recognised
        id=str(uuid.uuid5(CHUNK_NAMESPACE, content)),
        document_id=document.id,
        title=document.title,
        scheme=document.scheme,
        language=document.language,
        source_url=document.source_url,
        published=document.published,
        eligibility_rules=document.eligibility_rules,
        note=document.note,
        first_page=min(pages),
        last_page=max(pages),
        text=text,
        numbers_to_review=sum(to_review[page] for page in pages),
    )
