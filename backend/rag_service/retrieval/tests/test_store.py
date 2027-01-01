import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient

from backend.rag_service.retrieval.embedder import VECTOR_SIZE, Vector
from backend.rag_service.retrieval.models import Chunk
from backend.rag_service.retrieval.store import ChunkStore

TOPICS = {"pension": 0, "पेंशन": 0, "crop": 1, "फसल": 1}


class FakeEmbedder:
    """Puts texts about the same topic in the same direction, in any language."""

    def embed(self, text: str) -> Vector:
        vector = np.full(VECTOR_SIZE, 0.01, dtype=np.float32)
        for word, topic in TOPICS.items():
            if word in text.lower():
                vector[topic] = 1
        return vector


def chunk(text: str, language: str = "en") -> Chunk:
    return Chunk.model_validate(
        {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, text)),
            "document_id": "doc",
            "title": "Scheme",
            "scheme": "Test",
            "language": language,
            "source_url": "https://example.org",
            "first_page": 1,
            "last_page": 1,
            "text": text,
        }
    )


CHUNKS = [
    chunk("The pension is paid monthly"),
    chunk("Form 27B is needed for crop claims"),
    chunk("पेंशन हर महीने मिलती है", "hi"),
]


@pytest.fixture
def store() -> ChunkStore:
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbedder())
    fill(store, CHUNKS)
    return store


def fill(store: ChunkStore, chunks: list[Chunk]) -> None:
    store.replace_all(chunks, [FakeEmbedder().embed(c.text) for c in chunks])


def test_dense_search_finds_the_same_meaning_in_another_language(store: ChunkStore) -> None:
    results = store.search("पेंशन", mode="dense", limit=2)

    assert {r.chunk.language for r in results} == {"en", "hi"}


def test_keyword_search_finds_an_exact_code(store: ChunkStore) -> None:
    results = store.search("27B", mode="keyword")

    assert [r.chunk.text for r in results] == ["Form 27B is needed for crop claims"]


def test_hybrid_ranks_a_chunk_found_by_both_searches_first(store: ChunkStore) -> None:
    results = store.search("crop form")

    assert results[0].chunk == CHUNKS[1]
    assert results[0].score == pytest.approx(2 / 61, rel=0.05)


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_language_filter(store: ChunkStore, mode: str) -> None:
    results = store.search("pension पेंशन", language="hi", mode=mode)  # type: ignore[arg-type]

    assert [r.chunk.language for r in results] == ["hi"]


def test_replacing_removes_chunks_that_are_gone(store: ChunkStore) -> None:
    fill(store, CHUNKS[:1])

    assert store.count() == 1
