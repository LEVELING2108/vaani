import asyncio

import pytest

from backend.rag_service.generation.answer import (
    AnswerEvent,
    AnswerService,
    DoneEvent,
    ErrorEvent,
    SourcesEvent,
    TokenEvent,
)
from backend.rag_service.generation.llm_client import ModelBusyError, ModelError
from backend.rag_service.generation.tests.fakes import FakeModel, FakeSearcher, chunk
from backend.rag_service.retrieval.models import SearchResult

QUESTION = "दरमहा किती रक्कम मिळते?"
CHUNKS = [chunk("दरमहा रु.1500/-"), chunk("इतर")]


def ask(model: FakeModel, searcher: FakeSearcher | None = None) -> list[AnswerEvent]:
    service = AnswerService(searcher or FakeSearcher(CHUNKS), model)

    async def collect() -> list[AnswerEvent]:
        return [event async for event in service.answer(QUESTION)]

    return asyncio.run(collect())


def text_of(events: list[AnswerEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TokenEvent))


def test_answer_then_its_sources_then_done() -> None:
    events = ask(FakeModel("दरमहा ₹1500 ", "【1】", "."))

    assert text_of(events) == "दरमहा ₹1500 [1]."
    sources, done = events[-2:]
    assert isinstance(sources, SourcesEvent) and [s.number for s in sources.sources] == [1]
    assert isinstance(done, DoneEvent)
    assert (done.language, done.answered, done.unsupported_numbers) == ("mr", True, [])


def test_invented_number_is_reported() -> None:
    done = ask(FakeModel("दरमहा ₹1800 [1]."))[-1]

    assert isinstance(done, DoneEvent) and done.unsupported_numbers == ["1800"]


def test_no_answer_is_said_in_the_language_of_the_question() -> None:
    events = ask(FakeModel("NO_ANSWER"))

    assert "सापडले नाही" in text_of(events)
    assert isinstance(events[-1], DoneEvent) and not events[-1].answered


def test_model_is_not_called_when_search_finds_nothing() -> None:
    model = FakeModel("made up")

    events = ask(model, FakeSearcher([]))

    assert model.messages == []
    assert "सापडले नाही" in text_of(events)


@pytest.mark.parametrize(
    ("error", "code"), [(ModelBusyError(), "busy"), (ModelError(), "unavailable")]
)
def test_model_failure_ends_with_one_error_event(error: Exception, code: str) -> None:
    events = ask(FakeModel("दरमहा ", error=error))

    assert isinstance(events[-1], ErrorEvent) and events[-1].code == code
    assert not any(isinstance(event, DoneEvent) for event in events)


def test_search_failure_is_reported() -> None:
    class BrokenSearcher(FakeSearcher):
        def search_with_rules(self, question: str) -> list[SearchResult]:
            raise ConnectionError("qdrant is down")

    events = ask(FakeModel("x"), BrokenSearcher([]))

    assert events == [ErrorEvent(code="unavailable")]
