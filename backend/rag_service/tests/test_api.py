import json

import pytest
from fastapi.testclient import TestClient

from backend.rag_service.api import app, get_answers
from backend.rag_service.generation.answer import AnswerService
from backend.rag_service.generation.tests.fakes import FakeModel, FakeSearcher, chunk


@pytest.fixture
def client() -> TestClient:
    service = AnswerService(FakeSearcher([chunk("₹6,000 a year")]), FakeModel("₹6,000 ", "[1]"))
    app.dependency_overrides[get_answers] = lambda: service
    # without "with", the real models are not loaded
    return TestClient(app)


def test_answer_is_streamed_as_events(client: TestClient) -> None:
    response = client.post("/answer", json={"question": "How much is paid?"})

    assert response.headers["content-type"].startswith("text/event-stream")
    blocks = [block.split("\n") for block in response.text.strip().split("\n\n")]
    assert [block[0] for block in blocks] == [
        "event: token",
        "event: token",
        "event: sources",
        "event: done",
    ]
    sources = json.loads(blocks[2][1].removeprefix("data: "))["sources"]
    assert sources[0]["source_url"] == "https://example.org/doc.pdf"


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_bad_questions_are_rejected(client: TestClient, question: str) -> None:
    assert client.post("/answer", json={"question": question}).status_code == 422


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
