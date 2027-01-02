"""Keeps vectors on disk, so only new or changed chunks go through the model."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from backend.rag_service.retrieval.embedder import Embedder, Vector
from backend.rag_service.retrieval.models import Chunk

logger = logging.getLogger(__name__)

SAVE_EVERY = 25


def embed_chunks(
    chunks: Sequence[Chunk],
    split: Callable[[Chunk], list[str]],
    embedder: Embedder,
    path: Path,
    settings: str,
) -> list[Vector]:
    """A row of vectors for each chunk, one per part, in the order of the chunks.

    Work is saved as it goes, so a stopped run can resume. `settings` names the model and how
    chunks are split: with other settings, everything is embedded again.
    """
    known = _load(path, settings)
    missing = [chunk for chunk in chunks if chunk.id not in known]
    logger.info("%s chunks, %s to embed", len(chunks), len(missing))

    for done, chunk in enumerate(missing, start=1):
        # A part alone may not name its scheme. The title does, but in the language of the
        # document, and the scheme is always in English.
        parts = [f"{chunk.scheme}\n{chunk.title}\n{part}" for part in split(chunk)]
        known[chunk.id] = np.stack([embedder.embed(part) for part in parts])
        if done % SAVE_EVERY == 0:
            _save(path, settings, known)
            logger.info("embedded %s of %s", done, len(missing))

    current = {chunk.id: known[chunk.id] for chunk in chunks}
    _save(path, settings, current)
    return list(current.values())


def _load(path: Path, settings: str) -> dict[str, Vector]:
    if not path.exists():
        return {}
    with np.load(path) as saved:
        # vectors made in different ways cannot be compared with each other
        if "settings" not in saved or str(saved["settings"]) != settings:
            return {}
        ends = np.cumsum(saved["parts"])
        rows = np.split(saved["vectors"], ends[:-1])
        return dict(zip(saved["ids"].tolist(), rows, strict=True))


def _save(path: Path, settings: str, vectors: dict[str, Vector]) -> None:
    if not vectors:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"partial-{path.name}")
    np.savez(
        partial,
        settings=np.array(settings),
        ids=np.array(list(vectors)),
        parts=np.array([len(rows) for rows in vectors.values()]),
        vectors=np.concatenate(list(vectors.values())),
    )
    partial.replace(path)
