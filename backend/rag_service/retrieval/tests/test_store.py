import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from backend.rag_service.retrieval.embedder import VECTOR_SIZE, Vector
from backend.rag_service.retrieval.models import Chunk
from backend.rag_service.retrieval.store import COLLECTION, DENSE, ChunkStore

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
            "published": "2026-03-27",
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
    store.replace_all(chunks, [np.stack([FakeEmbedder().embed(c.text)]) for c in chunks])


def test_all_chunks_returns_what_is_stored(store: ChunkStore) -> None:
    assert sorted(store.all_chunks(), key=lambda c: c.id) == sorted(CHUNKS, key=lambda c: c.id)


def test_dense_search_finds_the_same_meaning_in_another_language(store: ChunkStore) -> None:
    results = store.search("पेंशन", mode="dense", limit=2)

    assert {r.chunk.language for r in results} == {"en", "hi"}


def test_keyword_search_finds_an_exact_code(store: ChunkStore) -> None:
    results = store.search("27B", mode="keyword")

    assert [r.chunk.text for r in results] == ["Form 27B is needed for crop claims"]


def test_hybrid_ranks_a_chunk_found_by_both_searches_first(store: ChunkStore) -> None:
    results = store.search("crop form", mode="hybrid")

    assert results[0].chunk == CHUNKS[1]
    assert results[0].score == pytest.approx(2 / 61, rel=0.05)


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_language_filter(store: ChunkStore, mode: str) -> None:
    results = store.search("pension पेंशन", language="hi", mode=mode)  # type: ignore[arg-type]

    assert [r.chunk.language for r in results] == ["hi"]


def test_replacing_removes_chunks_that_are_gone(store: ChunkStore) -> None:
    fill(store, CHUNKS[:1])

    assert store.count() == 1


def test_english_scheme_name_finds_a_document_in_another_language() -> None:
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbedder())
    hindi = CHUNKS[2].model_copy(update={"scheme": "Sanjay Gandhi pension"})
    fill(store, [CHUNKS[0], CHUNKS[1], hindi])

    results = store.search("Sanjay Gandhi", mode="keyword")

    assert [r.chunk.text for r in results] == [hindi.text]


def test_the_closest_part_decides_the_score_of_a_chunk() -> None:
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbedder())
    mixed, vague = chunk("pension and other rules"), chunk("general rules")
    embed = FakeEmbedder().embed
    pension, other = embed("pension"), embed("crop")
    store.replace_all([mixed, vague], [np.stack([other, pension]), np.stack([pension + other])])

    results = store.search("pension")

    # the average of its parts would only be as close as the vague chunk
    assert [r.chunk for r in results] == [mixed, vague]
    assert results[0].score == pytest.approx(1)
    assert results[1].score < 0.8


def test_an_index_with_one_vector_per_chunk_is_made_again() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config={
            DENSE: models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE)
        },
    )
    store = ChunkStore(client, FakeEmbedder())

    fill(store, CHUNKS)

    assert store.search("pension")[0].chunk in CHUNKS


def test_one_document_cannot_fill_every_place() -> None:
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbedder())
    long_document = [chunk(f"pension rule {number}") for number in range(6)]
    other = chunk("crop and pension").model_copy(update={"document_id": "other"})
    fill(store, [*long_document, other])

    results = store.search("pension", limit=5)

    assert [r.chunk.document_id for r in results].count("doc") == 3
    assert "other" in {r.chunk.document_id for r in results}


def test_eligibility_rules_of_the_scheme_are_always_added() -> None:
    store = ChunkStore(QdrantClient(":memory:"), FakeEmbedder())
    pensions = [
        chunk(f"pension {n}").model_copy(update={"document_id": f"doc-{n}"}) for n in range(5)
    ]
    rules = chunk("government employees are excluded").model_copy(
        update={"document_id": "rules", "eligibility_rules": True}
    )
    other_rules = chunk("crop rules").model_copy(
        update={"document_id": "other", "scheme": "Other", "eligibility_rules": True}
    )
    fill(store, [*pensions, rules, other_rules])

    results = store.search_with_rules("pension", limit=3)

    assert [r.chunk.document_id for r in results].count("rules") == 1
    assert results[-1].chunk == rules
    assert len(results) == 4
