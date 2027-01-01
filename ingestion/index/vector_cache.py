"""Keeps vectors on disk, so only new or changed chunks go through the model."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from backend.rag_service.retrieval.embedder import Embedder, Vector
from backend.rag_service.retrieval.models import Chunk

logger = logging.getLogger(__name__)

SAVE_EVERY = 25


def embed_chunks(
    chunks: Sequence[Chunk], embedder: Embedder, path: Path, model_id: str
) -> list[Vector]:
    """Vectors in the order of the chunks. Work is saved as it goes, so a stopped run can resume."""
    known = _load(path, model_id)
    missing = [chunk for chunk in chunks if chunk.id not in known]
    logger.info("%s chunks, %s to embed", len(chunks), len(missing))

    for done, chunk in enumerate(missing, start=1):
        known[chunk.id] = embedder.embed(chunk.search_text)
        if done % SAVE_EVERY == 0:
            _save(path, model_id, known)
            logger.info("embedded %s of %s", done, len(missing))

    current = {chunk.id: known[chunk.id] for chunk in chunks}
    _save(path, model_id, current)
    return list(current.values())


def _load(path: Path, model_id: str) -> dict[str, Vector]:
    if not path.exists():
        return {}
    with np.load(path) as saved:
        # vectors from different models cannot be compared with each other
        if str(saved["model_id"]) != model_id:
            return {}
        return dict(zip(saved["ids"].tolist(), saved["vectors"], strict=True))


def _save(path: Path, model_id: str, vectors: dict[str, Vector]) -> None:
    if not vectors:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"partial-{path.name}")
    np.savez(
        partial,
        model_id=np.array(model_id),
        ids=np.array(list(vectors)),
        vectors=np.stack(list(vectors.values())),
    )
    partial.replace(path)
