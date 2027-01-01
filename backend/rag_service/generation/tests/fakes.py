from collections.abc import AsyncIterator, Sequence
from datetime import date

from backend.rag_service.retrieval.models import Chunk, SearchResult


def chunk(
    text: str,
    title: str = "Scheme",
    numbers_to_review: int = 0,
    published: date = date(2026, 3, 27),
) -> Chunk:
    return Chunk(
        id="id",
        document_id="doc",
        title=title,
        scheme="Test",
        language="mr",
        source_url="https://example.org/doc.pdf",
        published=published,
        first_page=2,
        last_page=3,
        text=text,
        numbers_to_review=numbers_to_review,
    )


class FakeSearcher:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = chunks

    def search_with_rules(self, question: str) -> list[SearchResult]:
        return [SearchResult(chunk=chunk, score=1) for chunk in self._chunks]


class FakeModel:
    """Sends fixed pieces of text, then fails if an error is given."""

    def __init__(self, *pieces: str, error: Exception | None = None) -> None:
        self._pieces = pieces
        self._error = error
        self.messages: list[dict[str, str]] = []

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        self.messages = messages
        for piece in self._pieces:
            yield piece
        if self._error:
            raise self._error
