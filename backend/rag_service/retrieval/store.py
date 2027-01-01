"""Stores chunks in Qdrant and searches them by meaning and by keyword."""

from collections import Counter
from collections.abc import Sequence
from typing import Literal

from qdrant_client import QdrantClient, models

from backend.rag_service.retrieval.bm25 import (
    KeywordVector,
    document_vector,
    query_vector,
    tokenize,
)
from backend.rag_service.retrieval.embedder import VECTOR_SIZE, Embedder, Vector
from backend.rag_service.retrieval.models import Chunk, SearchResult

COLLECTION = "scheme_chunks"
DENSE = "dense"
KEYWORD = "bm25"
CANDIDATES = 20
# a long document could otherwise fill every place and hide a newer or more exact one
MAX_PER_DOCUMENT = 3
# the usual constant for rank fusion; Qdrant's own default is much smaller and favours rank 1
RRF_K = 60
UPLOAD_BATCH = 64

Mode = Literal["hybrid", "dense", "keyword"]


class ChunkStore:
    def __init__(self, client: QdrantClient, embedder: Embedder) -> None:
        self._client = client
        self._embedder = embedder

    def replace_all(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Make the collection hold exactly these chunks. Search keeps working meanwhile."""
        if not chunks:
            raise ValueError("no chunks to store")
        self._create_collection()
        # the English scheme name lets a question in English match a Hindi or Marathi document
        tokens = [tokenize(f"{chunk.scheme}\n{chunk.search_text}") for chunk in chunks]
        average_length = sum(map(len, tokens)) / len(tokens)
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={
                    DENSE: vector.tolist(),
                    KEYWORD: _sparse(document_vector(words, average_length)),
                },
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, vector, words in zip(chunks, vectors, tokens, strict=True)
        ]
        for start in range(0, len(points), UPLOAD_BATCH):
            self._client.upsert(COLLECTION, points[start : start + UPLOAD_BATCH], wait=True)

        current = models.HasIdCondition(has_id=[chunk.id for chunk in chunks])
        self._client.delete(
            COLLECTION, models.FilterSelector(filter=models.Filter(must_not=[current])), wait=True
        )

    def search(
        self,
        question: str,
        language: str | None = None,
        limit: int = 5,
        mode: Mode = "hybrid",
    ) -> list[SearchResult]:
        only = None
        if language:
            match = models.MatchValue(value=language)
            only = models.Filter(must=[models.FieldCondition(key="language", match=match)])

        searches = []
        if mode != "keyword":
            vector = self._embedder.embed(question).tolist()
            searches.append(
                models.Prefetch(query=vector, using=DENSE, filter=only, limit=CANDIDATES)
            )
        if mode != "dense":
            keywords = _sparse(query_vector(question))
            searches.append(
                models.Prefetch(query=keywords, using=KEYWORD, filter=only, limit=CANDIDATES)
            )

        if len(searches) == 1:
            response = self._client.query_points(
                COLLECTION,
                query=searches[0].query,
                using=searches[0].using,
                query_filter=only,
                limit=CANDIDATES,
            )
        else:
            response = self._client.query_points(
                COLLECTION,
                prefetch=searches,
                query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
                limit=2 * CANDIDATES,
            )
        results: list[SearchResult] = []
        taken: Counter[str] = Counter()
        for point in response.points:
            chunk = Chunk.model_validate(point.payload)
            if taken[chunk.document_id] < MAX_PER_DOCUMENT and len(results) < limit:
                taken[chunk.document_id] += 1
                results.append(SearchResult(chunk=chunk, score=point.score))
        return results

    def search_with_rules(self, question: str, limit: int = 5) -> list[SearchResult]:
        """Search, then add the eligibility rules of the scheme that most results are about.

        People ask about their own case, "I have a government job", and the list of exclusions
        often ranks too low to be found. Without it the language model guesses.
        """
        results = self.search(question, limit=limit)
        if not results:
            return results
        scheme = Counter(result.chunk.scheme for result in results).most_common(1)[0][0]
        rules = models.Filter(
            must=[
                models.FieldCondition(key="scheme", match=models.MatchValue(value=scheme)),
                models.FieldCondition(key="eligibility_rules", match=models.MatchValue(value=True)),
            ]
        )
        response = self._client.query_points(
            COLLECTION,
            query=self._embedder.embed(question).tolist(),
            using=DENSE,
            query_filter=rules,
            limit=1,
        )
        found = {result.chunk.id for result in results}
        for point in response.points:
            chunk = Chunk.model_validate(point.payload)
            if chunk.id not in found:
                results.append(SearchResult(chunk=chunk, score=point.score))
        return results

    def all_chunks(self) -> list[Chunk]:
        points, _ = self._client.scroll(COLLECTION, limit=self.count())
        return [Chunk.model_validate(point.payload) for point in points]

    def count(self) -> int:
        return self._client.count(COLLECTION).count

    def _create_collection(self) -> None:
        if self._client.collection_exists(COLLECTION):
            return
        self._client.create_collection(
            COLLECTION,
            vectors_config={
                DENSE: models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                KEYWORD: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        self._client.create_payload_index(COLLECTION, "language", models.PayloadSchemaType.KEYWORD)


def _sparse(vector: KeywordVector) -> models.SparseVector:
    return models.SparseVector(indices=vector.indices, values=vector.values)
