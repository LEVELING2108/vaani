import asyncio
import json

import httpx
import pytest

from backend.rag_service.generation.llm_client import (
    ModelBusyError,
    ModelError,
    OpenAICompatibleModel,
)


def run(response: httpx.Response, requests: list[httpx.Request]) -> list[str]:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return response

    async def collect() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_client:
            model = OpenAICompatibleModel(
                "https://llm.test/v1", "key", "some-model", "none", http_client
            )
            return [text async for text in model.stream([{"role": "user", "content": "hi"}])]

    return asyncio.run(collect())


def test_text_is_read_from_the_stream() -> None:
    chunks = [{"role": "assistant"}, {"content": "₹6,000 "}, {"content": "[1]"}, {}]
    lines = ["data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) for delta in chunks]
    body = "\n\n".join([*lines, 'data: {"choices": []}', "data: [DONE]"]) + "\n\n"
    requests: list[httpx.Request] = []

    texts = run(
        httpx.Response(200, text=body, headers={"content-type": "text/event-stream"}), requests
    )

    assert texts == ["₹6,000 ", "[1]"]
    sent = json.loads(requests[0].content)
    assert (sent["model"], sent["temperature"], sent["stream"]) == ("some-model", 0, True)


@pytest.mark.parametrize(
    ("status", "error"), [(429, ModelBusyError), (401, ModelError), (500, ModelError)]
)
def test_failures_are_reported_without_retrying(status: int, error: type[Exception]) -> None:
    requests: list[httpx.Request] = []

    with pytest.raises(error):
        run(httpx.Response(status, headers={"retry-after": "30"}, json={}), requests)

    assert len(requests) == 1


def test_a_busy_model_says_how_long_to_wait() -> None:
    with pytest.raises(ModelBusyError) as caught:
        run(httpx.Response(429, json={}, headers={"retry-after": "12"}), [])

    assert caught.value.retry_after == 12
