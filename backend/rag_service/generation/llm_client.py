"""Talks to the language model through an OpenAI-compatible API, such as Groq's."""

from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx
import openai


class ModelBusyError(RuntimeError):
    """The model's request limit is used up for now."""


class ModelError(RuntimeError):
    """The model could not answer."""


class LanguageModel(Protocol):
    def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]: ...


class OpenAICompatibleModel:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        reasoning_effort: str,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        # a retry waits until the request limit resets, up to a minute of silence for the
        # person asking, so report the failure at once instead
        self._client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=30,
            max_retries=0,
            http_client=http_client,
        )
        self._model = model
        self._reasoning_effort = reasoning_effort

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            # the same question should get the same answer
            "temperature": 0,
            # includes the model's thinking, which is not shown
            "max_completion_tokens": 2000,
            "reasoning_effort": self._reasoning_effort,
            "stream": True,
        }
        try:
            async for chunk in await self._client.chat.completions.create(**request):
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.RateLimitError as error:
            raise ModelBusyError("request limit reached") from error
        except openai.OpenAIError as error:
            raise ModelError(type(error).__name__) from error
