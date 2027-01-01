"""Keeps model replies on disk, because only so many requests a day are allowed."""

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from backend.rag_service.config import Settings
from backend.rag_service.generation.llm_client import (
    LanguageModel,
    ModelBusyError,
    OpenAICompatibleModel,
)

logger = logging.getLogger(__name__)

Messages = list[dict[str, str]]

# Groq limits tokens per minute and per day. A wait of up to a minute and a half means that only
# the minute is used up.
MINUTE = 90
DAY = 24 * 60 * 60

REPLIES = Path("data/eval")

# from another maker than the model that answers, which could be kind to its own mistakes
JUDGE_MODEL = "qwen/qwen3.8-27b"
# it writes its reason before the verdict; hidden thinking on top would use up the 1,000 tokens
# it may write in a minute
JUDGE_EFFORT = "none"
JUDGE_MAX_TOKENS = 400


class SavedModel:
    """Answers from the file when it can, and otherwise asks the model and saves the reply.

    Replies are found by the exact messages and model settings, so a change to the prompt or
    to the search asks again, and everything else is free.
    """

    def __init__(
        self,
        model: LanguageModel,
        settings: str,
        path: Path,
        wait: Callable[[float], Awaitable[None]] = asyncio.sleep,
        longest_wait: float = MINUTE,
    ) -> None:
        self._model = model
        self._settings = settings
        self._path = path
        self._wait = wait
        self._longest_wait = longest_wait
        self._used_up = False
        self._replies: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._replies[row["key"]] = row["reply"]

    async def stream(self, messages: Messages) -> AsyncIterator[str]:
        key = self._key(messages)
        if key not in self._replies:
            self._save(key, await self._ask(messages))
        yield self._replies[key]

    async def _ask(self, messages: Messages) -> str:
        if self._used_up:
            raise ModelBusyError
        while True:
            try:
                reply = "".join([piece async for piece in self._model.stream(messages)])
            except ModelBusyError as error:
                if error.retry_after is None or error.retry_after > self._longest_wait:
                    self._used_up = True
                    raise
                if error.retry_after > MINUTE:
                    logger.warning("waiting %.0f minutes for the limit", error.retry_after / 60)
                await self._wait(error.retry_after + 1)
            else:
                return reply

    def _key(self, messages: Messages) -> str:
        text = json.dumps([self._settings, messages], ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def _save(self, key: str, reply: str) -> None:
        self._replies[key] = reply
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")


def answer_model(settings: Settings, folder: Path, longest_wait: float = MINUTE) -> SavedModel:
    """The model that answers people, with the settings that the service uses."""
    name, effort = settings.llm_model, settings.llm_reasoning_effort
    return _saved(settings, name, effort, folder / "answers.jsonl", longest_wait)


def judge_model(settings: Settings, folder: Path, longest_wait: float = MINUTE) -> SavedModel:
    path = folder / "judgements.jsonl"
    return _saved(settings, JUDGE_MODEL, JUDGE_EFFORT, path, longest_wait, JUDGE_MAX_TOKENS)


def _saved(
    settings: Settings,
    name: str,
    effort: str,
    path: Path,
    longest_wait: float,
    max_tokens: int = 2000,
) -> SavedModel:
    if settings.groq_api_key is None:
        raise SystemExit("GROQ_API_KEY is missing, add it to .env")
    key = settings.groq_api_key.get_secret_value()
    model = OpenAICompatibleModel(settings.llm_base_url, key, name, effort, max_tokens=max_tokens)
    return SavedModel(model, f"{name}/{effort}", path, longest_wait=longest_wait)
