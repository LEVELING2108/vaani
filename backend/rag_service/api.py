"""HTTP API of the RAG service: uvicorn backend.rag_service.api:app"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.generation.answer import AnswerEvent, AnswerService
from backend.rag_service.generation.language import Language
from backend.rag_service.generation.llm_client import OpenAICompatibleModel
from backend.rag_service.retrieval.embedder import BgeM3Embedder
from backend.rag_service.retrieval.models import SearchResult
from backend.rag_service.retrieval.store import ChunkStore

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


class AnswerRequest(BaseModel):
    question: Question
    # language of the answer; worked out from the question when missing
    language: Language | None = None


class RetrieveRequest(BaseModel):
    question: Question
    language: Language | None = None
    limit: int = Field(default=5, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models once, when the service starts."""
    settings = Settings()
    if settings.groq_api_key is None:
        raise RuntimeError("GROQ_API_KEY is missing, add it to .env")
    client = QdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key, check_compatibility=False
    )
    app.state.store = ChunkStore(client, BgeM3Embedder())
    app.state.answers = AnswerService(
        app.state.store,
        OpenAICompatibleModel(
            base_url=settings.llm_base_url,
            api_key=settings.groq_api_key.get_secret_value(),
            model=settings.llm_model,
            reasoning_effort=settings.llm_reasoning_effort,
        ),
    )
    yield
    client.close()


app = FastAPI(title="Vaani RAG service", lifespan=lifespan)


def get_store(request: Request) -> ChunkStore:
    store: ChunkStore = request.app.state.store
    return store


def get_answers(request: Request) -> AnswerService:
    answers: AnswerService = request.app.state.answers
    return answers


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve(
    body: RetrieveRequest, store: Annotated[ChunkStore, Depends(get_store)]
) -> list[SearchResult]:
    """The passages that match a question, best first."""
    return store.search(body.question, body.language, body.limit)


@app.post("/answer")
async def answer(
    body: AnswerRequest, answers: Annotated[AnswerService, Depends(get_answers)]
) -> StreamingResponse:
    """Stream the answer as server-sent events: token, sources, done or error."""
    events = answers.answer(body.question, body.language)
    return StreamingResponse(
        (_to_sse(event) async for event in events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


def _to_sse(event: AnswerEvent) -> str:
    return f"event: {event.event}\ndata: {event.model_dump_json(exclude={'event'})}\n\n"
