from datetime import date
from pathlib import Path

import numpy as np

from backend.rag_service.retrieval.embedder import Vector
from backend.rag_service.retrieval.models import Chunk
from ingestion.index.chunking import chunk_document
from ingestion.index.documents import Document, Page
from ingestion.index.vector_cache import embed_chunks


class CountingEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, text: str) -> Vector:
        self.texts.append(text)
        return np.array([len(text), 1], dtype=np.float32)


def make_chunks(*texts: str) -> list[Chunk]:
    pages = [Page(number=1, text="\n".join(f"{text}." for text in texts))]
    document = Document(
        id="doc",
        title="T",
        scheme="S",
        language="en",
        source_url="u",
        published=date(2026, 3, 19),
        pages=pages,
    )
    return chunk_document(document, lambda text: len(text.split()), 1, 0)


def words(chunk: Chunk) -> list[str]:
    return chunk.text.split()


def test_only_new_chunks_are_embedded(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    embedder = CountingEmbedder()
    first = embed_chunks(make_chunks("one", "three"), words, embedder, path, "model")

    second = embed_chunks(make_chunks("one", "three", "seventeen"), words, embedder, path, "model")

    assert embedder.texts == ["S\nT\none.", "S\nT\nthree.", "S\nT\nseventeen."]
    assert [v.tolist() for v in second[:2]] == [v.tolist() for v in first]


def test_chunks_with_different_numbers_of_parts_are_read_back_correctly(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    chunks = make_chunks("one", "three")
    parts = {chunks[0].id: ["a", "bb", "ccc"], chunks[1].id: ["dddd"]}
    embedder = CountingEmbedder()
    first = embed_chunks(chunks, lambda c: parts[c.id], embedder, path, "model")

    second = embed_chunks(chunks, lambda c: parts[c.id], embedder, path, "model")

    assert len(embedder.texts) == 4
    assert [v.shape for v in second] == [(3, 2), (1, 2)]
    assert [v.tolist() for v in second] == [v.tolist() for v in first]


def test_other_settings_start_again(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    embedder = CountingEmbedder()
    embed_chunks(make_chunks("one"), words, embedder, path, "model")

    embed_chunks(make_chunks("one"), words, embedder, path, "other model")

    assert len(embedder.texts) == 2


def test_a_file_from_an_older_version_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    np.savez(path, model_id=np.array("model"), ids=np.array(["x"]), vectors=np.ones((1, 2)))
    embedder = CountingEmbedder()

    embed_chunks(make_chunks("one"), words, embedder, path, "model")

    assert len(embedder.texts) == 1
