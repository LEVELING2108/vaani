"""Answers a question: search, ask the model, and report the sources it used."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Literal, Protocol

from pydantic import BaseModel

from backend.rag_service.generation.citations import Citation, cited_sources
from backend.rag_service.generation.language import Language, question_language
from backend.rag_service.generation.llm_client import LanguageModel, ModelBusyError, ModelError
from backend.rag_service.generation.numbers import unsupported_numbers
from backend.rag_service.generation.prompts import NO_ANSWER_TEXT, build_messages
from backend.rag_service.generation.stream import clean_stream
from backend.rag_service.retrieval.models import SearchResult

logger = logging.getLogger(__name__)


class TokenEvent(BaseModel):
    event: Literal["token"] = "token"
    text: str


class SourcesEvent(BaseModel):
    event: Literal["sources"] = "sources"
    sources: list[Citation]


class DoneEvent(BaseModel):
    event: Literal["done"] = "done"
    language: Language
    answered: bool
    # numbers in the answer that are in none of the passages, so they may be invented
    unsupported_numbers: list[str] = []
    latency_ms: int


class ErrorEvent(BaseModel):
    event: Literal["error"] = "error"
    code: Literal["busy", "unavailable"]


AnswerEvent = TokenEvent | SourcesEvent | DoneEvent | ErrorEvent


class Searcher(Protocol):
    def search_with_rules(self, question: str) -> list[SearchResult]: ...


class AnswerService:
    def __init__(self, searcher: Searcher, model: LanguageModel) -> None:
        self._searcher = searcher
        self._model = model

    async def answer(
        self, question: str, language: Language | None = None
    ) -> AsyncIterator[AnswerEvent]:
        started = time.monotonic()
        language = language or question_language(question)
        try:
            # search runs the embedding model, so keep it off the event loop
            results = await asyncio.to_thread(self._searcher.search_with_rules, question)
        except Exception:
            logger.exception("search failed")
            yield ErrorEvent(code="unavailable")
            return

        chunks = [result.chunk for result in results]
        text = ""
        if chunks:
            pieces = self._model.stream(build_messages(question, chunks, language))
            try:
                async for piece in clean_stream(pieces, len(chunks)):
                    text += piece
                    yield TokenEvent(text=piece)
            except ModelBusyError:
                logger.warning("language model is busy")
                yield ErrorEvent(code="busy")
                return
            except ModelError as error:
                logger.error("language model failed: %s", error)
                yield ErrorEvent(code="unavailable")
                return

        if not text:
            yield TokenEvent(text=NO_ANSWER_TEXT[language])
        yield SourcesEvent(sources=cited_sources(text, chunks))
        yield DoneEvent(
            language=language,
            answered=bool(text),
            unsupported_numbers=unsupported_numbers(text, chunks, question),
            latency_ms=round((time.monotonic() - started) * 1000),
        )
