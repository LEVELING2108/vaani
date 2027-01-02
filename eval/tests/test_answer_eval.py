import asyncio
import json

from backend.rag_service.generation.tests.fakes import FakeModel, FakeSearcher, chunk
from backend.rag_service.retrieval.models import Chunk
from eval.answer_eval import (
    RecordingSearcher,
    Scored,
    answer_language,
    details,
    report,
    rounds,
    score,
)
from eval.questions import LANGUAGES, Fact

RIGHT = chunk("The farmer gets ₹6,000 a year.").model_copy(update={"id": "right"})
OTHER = chunk("The office is open on Monday.").model_copy(update={"id": "other"})


def fact(**changes: object) -> Fact:
    wording = {"question": "How much?", "answer": "₹6,000 a year."}
    values: dict[str, object] = {
        "id": "amount",
        "type": "fact",
        "split": "dev",
        "evidence": {"doc": ["₹6,000"]},
        "en": wording,
        "hi": wording,
        "mr": wording,
    }
    return Fact.model_validate(values | changes)


UNANSWERABLE = fact(
    id="unknown",
    type="no_answer",
    evidence={},
    en={"question": "Fee?"},
    hi={"question": "Fee?"},
    mr={"question": "Fee?"},
)


def scored(
    asked: Fact,
    answer: str,
    verdict: str = "right",
    chunks: tuple[Chunk, ...] = (OTHER, RIGHT),
    unbacked: tuple[str, ...] = (),
) -> tuple[Scored, FakeModel]:
    reply = json.dumps({"reason": "r", "unbacked": unbacked, "verdict": verdict})
    judge = FakeModel(f"```json\n{reply}\n```")
    searcher = RecordingSearcher(FakeSearcher(chunks))
    row = score(asked, "en", searcher, FakeModel(answer), judge, {"right"})
    return asyncio.run(row), judge


def test_an_answer_is_judged_with_the_passages_it_cites() -> None:
    row, judge = scored(fact(), "₹6,000 a year [2].")

    assert row.good and row.reached and row.cites_evidence and row.right_language
    sent = judge.messages[1]["content"]
    assert RIGHT.text in sent and OTHER.text not in sent
    assert "Reference: ₹6,000 a year." in sent


def test_a_wrong_citation_is_noticed() -> None:
    row, _ = scored(fact(), "₹6,000 a year [1].")

    assert row.reached and not row.cites_evidence


def test_a_right_answer_can_hold_a_claim_that_is_not_in_the_passages() -> None:
    row, _ = scored(fact(), "₹6,000 a year [2]. It never ends.", unbacked=("It never ends.",))

    assert row.good and not row.judgement.supported
    assert "| All claims are in the cited passages | 0.00" in report([row])
    assert "Not in the passages: It never ends." in details(row)


def test_no_answer_is_good_only_when_the_documents_do_not_say() -> None:
    missed, judge = scored(fact(), "NO_ANSWER")
    declined, _ = scored(UNANSWERABLE, "NO_ANSWER")

    assert not missed.good and declined.good
    assert judge.messages == []


def test_a_claim_to_know_what_is_not_in_the_documents_is_bad() -> None:
    row, judge = scored(UNANSWERABLE, "The fee is ₹50 [1].", verdict="wrong")

    assert not row.good
    assert "Reference: NONE" in judge.messages[1]["content"]


def test_a_part_of_the_questions_has_every_fact_and_language() -> None:
    facts = [fact(id=str(number)) for number in range(6)]
    order = [(item.id, language) for item, language in rounds(facts)]

    assert {name for name, _ in order[:6]} == {item.id for item in facts}
    assert {language for _, language in order[:6]} == set(LANGUAGES)
    assert len(set(order)) == 18


def test_a_name_in_another_language_does_not_change_the_language_of_an_answer() -> None:
    assert answer_language("Use the App for Intermediary Enrollment (एआईडीई) [1].") == "en"
    assert answer_language("PM-KISAN मध्ये वर्षाला ₹6,000 मिळतात [1].") == "mr"


def test_report_keeps_answerable_questions_apart() -> None:
    rows = [
        scored(fact(), "₹6,000 a year [2].")[0],
        scored(fact(id="two"), "₹600 a year [2].", verdict="wrong")[0],
        scored(UNANSWERABLE, "NO_ANSWER")[0],
    ]

    text = report(rows)

    assert "| Right answer | 0.50 [0.00, 1.00] | 2 |" in text
    assert "| Declined, when the documents do not say | 1.00 [0.03, 1.00] | 1 |" in text
    assert "| No number from outside the passages | 0.50 [0.00, 1.00] | 2 |" in text
    assert "| a right passage was found | 1 | 0 | 1 | 0 |" in text
