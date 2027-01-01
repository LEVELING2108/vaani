import re
from pathlib import Path

import pytest

from backend.rag_service.retrieval.models import Chunk
from eval.questions import LANGUAGES, Fact, find_answers, load_facts

FACTS = load_facts()
YES_OR_NO = {"en": ("Yes", "No"), "hi": ("हाँ", "नहीं"), "mr": ("होय", "नाही")}


def chunk(number: int, text: str, document_id: str = "rules") -> Chunk:
    return Chunk.model_validate(
        {
            "id": str(number),
            "document_id": document_id,
            "title": "Scheme",
            "scheme": "Test",
            "language": "hi",
            "source_url": "https://example.org",
            "published": "2026-03-27",
            "first_page": 1,
            "last_page": 1,
            "text": text,
        }
    )


def fact(**changes: object) -> Fact:
    wording = {"question": "How much?", "answer": "1,500"}
    values = {
        "id": "amount",
        "type": "fact",
        "split": "dev",
        "evidence": {"rules": ["1,500 a month"]},
        "en": wording,
        "hi": wording,
        "mr": wording,
    }
    return Fact.model_validate(values | changes)


def test_no_question_is_asked_twice() -> None:
    questions = [fact.wording(language).question for fact in FACTS for language in LANGUAGES]

    assert len(set(questions)) == len(questions)


@pytest.mark.parametrize("item", FACTS, ids=lambda item: item.id)
def test_wordings_are_in_their_language(item: Fact) -> None:
    for language in LANGUAGES:
        devanagari = re.search("[\u0900-\u097f]", item.wording(language).question)
        assert bool(devanagari) == (language != "en")


@pytest.mark.parametrize("item", [f for f in FACTS if f.type == "yes_no"], ids=lambda item: item.id)
def test_yes_no_answers_agree_in_all_languages(item: Fact) -> None:
    verdicts = set()
    for language, (yes, no) in YES_OR_NO.items():
        answer = getattr(item, language).answer
        assert answer.startswith((yes, no)), answer
        verdicts.add(answer.startswith(yes))

    assert len(verdicts) == 1


def test_numbers_in_hindi_and_marathi_answers_agree() -> None:
    """A wrong digit is easy to miss when reading. English often spells a number as a word."""
    different = {}
    for item in FACTS:
        found = {
            language: set(re.findall(r"\d[\d,.]*\d|\d", item.wording(language).answer or ""))
            for language in ("hi", "mr")
        }
        if found["hi"] != found["mr"]:
            different[item.id] = found

    assert different == {}


def test_every_scheme_has_questions_for_settings_and_for_the_final_score() -> None:
    splits: dict[str | None, set[str]] = {}
    for item in FACTS:
        splits.setdefault(item.scheme, set()).add(item.split)

    assert all(found == {"dev", "test"} for found in splits.values())


def test_passages_are_found_by_quote_despite_line_breaks_and_invisible_characters() -> None:
    chunks = [chunk(1, "pays\n1,500  a mon\u200dth"), chunk(2, "pays 1,200 a month")]

    assert find_answers([fact()], chunks) == {"amount": {"1"}}


def test_a_quote_only_counts_in_its_own_document() -> None:
    chunks = [chunk(1, "1,500 a month"), chunk(2, "1,500 a month", document_id="old-rules")]

    assert find_answers([fact()], chunks) == {"amount": {"1"}}


def test_a_quote_that_is_nowhere_is_an_error() -> None:
    with pytest.raises(ValueError, match="amount: rules has no passage"):
        find_answers([fact()], [chunk(1, "pays 1,200 a month")])


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence": {}},
        {"type": "no_answer"},
        {"type": "no_answer", "evidence": {}},
        {"mr": {"question": "किती?"}},
    ],
)
def test_answers_and_evidence_are_needed_except_for_no_answer(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="only no_answer questions"):
        fact(**changes)


def test_the_same_id_twice_is_an_error(tmp_path: Path) -> None:
    block = (
        '[[fact]]\nid = "fee"\ntype = "no_answer"\nsplit = "dev"\n'
        'en.question = "Fee?"\nhi.question = "फ़ीस?"\nmr.question = "फी?"\n'
    )
    path = tmp_path / "questions.toml"
    path.write_text(block * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="same fact id twice"):
        load_facts(path)
