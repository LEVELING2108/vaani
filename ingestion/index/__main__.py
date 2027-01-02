"""Build the search index: python -m ingestion.index"""

import argparse
import logging
from pathlib import Path

from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.retrieval.embedder import MODEL_ID, BgeM3Embedder, TokenCounter
from backend.rag_service.retrieval.store import ChunkStore
from ingestion.index.chunking import PIECE_TOKENS, chunk_document, split_for_search
from ingestion.index.documents import load_documents
from ingestion.index.vector_cache import embed_chunks


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ingestion.index", description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("ingestion/documents.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--embed-only", action="store_true", help="do not load into Qdrant")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    documents = load_documents(args.manifest, args.data_dir / "processed")
    count_tokens = TokenCounter()
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, count_tokens)]

    embedder = BgeM3Embedder()
    vectors = embed_chunks(
        chunks,
        lambda chunk: split_for_search(chunk.text, count_tokens, PIECE_TOKENS),
        embedder,
        args.data_dir / "index" / "vectors.npz",
        f"{MODEL_ID}/{PIECE_TOKENS} tokens/scheme, title",
    )
    if args.embed_only:
        return

    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    store = ChunkStore(client, embedder)
    store.replace_all(chunks, vectors)
    logging.info("%s documents, %s chunks in Qdrant", len(documents), store.count())


if __name__ == "__main__":
    main()
