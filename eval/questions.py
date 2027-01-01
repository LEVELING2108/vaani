"""Loads the evaluation questions and finds the passages that answer them."""

import re
import tomllib
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, model_validator

from backend.rag_service.retrieval.models import Chunk

QUESTIONS = Path("eval/dataset/questions.toml")

Language = Literal["en", "hi", "mr"]
Split = Literal["dev", "test"]
LANGUAGES: tuple[Language, ...] = get_args(Language)

# OCR text has these scattered inside words, where nobody can see them
INVISIBLE = re.compile("[\u200b-\u200d\ufeff]")


class Wording(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    answer: str | None = None


class Fact(BaseModel):
    """One thing a person could ask, worded in three languages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    scheme: str | None = None
    type: Literal["fact", "list", "yes_no", "latest", "no_answer"]
    split: Split
    # document id to the words that prove the answer, any one of which is enough
    evidence: dict[str, list[str]] = {}
    en: Wording
    hi: Wording
    mr: Wording

    @model_validator(mode="after")
    def check_answers(self) -> "Fact":
        answerable = self.type != "no_answer"
        for language in LANGUAGES:
            if (self.wording(language).answer is not None) != answerable:
                raise ValueError(f"{self.id}: only no_answer questions have no {language} answer")
        if bool(self.evidence) != answerable:
            raise ValueError(f"{self.id}: only no_answer questions have no evidence")
        return self

    def wording(self, language: Language) -> Wording:
        wordings: dict[Language, Wording] = {"en": self.en, "hi": self.hi, "mr": self.mr}
        return wordings[language]


def load_facts(path: Path = QUESTIONS) -> list[Fact]:
    with path.open("rb") as file:
        facts = [Fact.model_validate(row) for row in tomllib.load(file)["fact"]]
    if len({fact.id for fact in facts}) != len(facts):
        raise ValueError(f"{path} has the same fact id twice")
    return facts


def find_answers(facts: Sequence[Fact], chunks: Sequence[Chunk]) -> dict[str, set[str]]:
    """Ids of the passages that answer each fact.

    The questions quote the documents and do not name passages, so they stay valid when
    the documents are split differently. A quote that is nowhere to be found is an error:
    silently, it would count a correct search result as wrong.
    """
    texts = [(chunk, _plain(chunk.text)) for chunk in chunks]
    answers: dict[str, set[str]] = {}
    missing: list[str] = []
    for fact in facts:
        answers[fact.id] = set()
        for document_id, quotes in fact.evidence.items():
            for quote in quotes:
                wanted = _plain(quote)
                found = {
                    chunk.id
                    for chunk, text in texts
                    if chunk.document_id == document_id and wanted in text
                }
                if not found:
                    missing.append(f"{fact.id}: {document_id} has no passage with {quote!r}")
                answers[fact.id] |= found
    if missing:
        raise ValueError("\n".join(missing))
    return answers


def _plain(text: str) -> str:
    return " ".join(INVISIBLE.sub("", unicodedata.normalize("NFC", text)).split())
