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


def test_only_new_chunks_are_embedded(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    embedder = CountingEmbedder()
    first = embed_chunks(make_chunks("one", "three"), embedder, path, "model")

    second = embed_chunks(make_chunks("one", "three", "seventeen"), embedder, path, "model")

    assert embedder.texts == ["T\none.", "T\nthree.", "T\nseventeen."]
    assert [v.tolist() for v in second[:2]] == [v.tolist() for v in first]


def test_another_model_starts_again(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    embedder = CountingEmbedder()
    embed_chunks(make_chunks("one"), embedder, path, "model")

    embed_chunks(make_chunks("one"), embedder, path, "other model")

    assert len(embedder.texts) == 2
