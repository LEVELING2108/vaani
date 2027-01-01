"""Try a search from the command line: python -m backend.rag_service.retrieval "question" """

import argparse
import sys

from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.retrieval.embedder import BgeM3Embedder
from backend.rag_service.retrieval.store import DEFAULT_MODE, ChunkStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m backend.rag_service.retrieval")
    parser.add_argument("question")
    parser.add_argument("--language", choices=["en", "hi", "mr"], help="only this language")
    parser.add_argument("--mode", choices=["hybrid", "dense", "keyword"], default=DEFAULT_MODE)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    store = ChunkStore(client, BgeM3Embedder())

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to another encoding
    for rank, result in enumerate(
        store.search(args.question, args.language, args.limit, args.mode), start=1
    ):
        chunk = result.chunk
        print(f"\n{rank}. [{chunk.language}] {chunk.title}")
        print(f"   {chunk.published}, page {chunk.first_page}, {chunk.source_url}")
        print(f"   {chunk.text[:300].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
