import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from backend.rag_service.generation.llm_client import ModelBusyError
from eval.saved import DAY, Messages, SavedModel


class CountingModel:
    """Fails with the given errors first, then replies with the number of the request."""

    def __init__(self, *errors: ModelBusyError) -> None:
        self._errors = list(errors)
        self.requests = 0

    async def stream(self, messages: Messages) -> AsyncIterator[str]:
        if self._errors:
            raise self._errors.pop(0)
        self.requests += 1
        yield "reply "
        yield str(self.requests)


def ask(model: SavedModel, question: str) -> str:
    async def collect() -> str:
        messages = [{"role": "user", "content": question}]
        return "".join([piece async for piece in model.stream(messages)])

    return asyncio.run(collect())


def test_the_same_question_is_asked_once_even_in_a_later_run(tmp_path: Path) -> None:
    path = tmp_path / "new folder" / "replies.jsonl"
    model = CountingModel()

    assert ask(SavedModel(model, "a", path), "कितना?") == "reply 1"
    assert ask(SavedModel(model, "a", path), "कितना?") == "reply 1"
    assert ask(SavedModel(model, "other settings", path), "कितना?") == "reply 2"


def test_waits_for_the_minute_limit_and_stops_at_the_daily_limit(tmp_path: Path) -> None:
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    path = tmp_path / "replies.jsonl"
    model = CountingModel(ModelBusyError(retry_after=20), ModelBusyError(retry_after=800))
    ask(SavedModel(CountingModel(), "a", path), "saved before")
    saved = SavedModel(model, "a", path, wait)

    for question in ("one", "two"):
        with pytest.raises(ModelBusyError):
            ask(saved, question)

    assert waits == [21]
    # the daily limit is not tried again, but saved replies still work
    assert model.requests == 0
    assert ask(saved, "saved before") == "reply 1"


def test_can_wait_for_the_daily_limit(tmp_path: Path) -> None:
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    model = CountingModel(ModelBusyError(retry_after=800))
    saved = SavedModel(model, "a", tmp_path / "replies.jsonl", wait, longest_wait=DAY)

    assert ask(saved, "one") == "reply 1"
    assert waits == [801]
