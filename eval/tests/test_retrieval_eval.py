from backend.rag_service.retrieval.models import Chunk, SearchResult
from backend.rag_service.retrieval.store import Mode
from eval.questions import Fact
from eval.retrieval_eval import SCORES, misses, per_fact, rank_all, report
from eval.tests.test_questions import chunk, fact

RIGHT = chunk(1, "1,500 a month")
WRONG = chunk(2, "something else")
UNANSWERABLE = fact(
    id="fee",
    type="no_answer",
    evidence={},
    en={"question": "Fee?"},
    hi={"question": "फ़ीस?"},
    mr={"question": "फी?"},
)


class FakeStore:
    """Hybrid search puts the right passage second and keyword search does not find it."""

    def search(self, question: str, *, limit: int, mode: Mode) -> list[SearchResult]:
        found: dict[Mode, list[Chunk]] = {
            "hybrid": [WRONG, RIGHT],
            "dense": [RIGHT, WRONG],
            "keyword": [WRONG],
        }
        return [SearchResult(chunk=item, score=1) for item in found[mode][:limit]]

    def search_with_rules(self, question: str) -> list[SearchResult]:
        return self.search(question, limit=1, mode="hybrid")


def test_rankings_say_which_places_hold_a_right_passage() -> None:
    amount = fact(
        en={"question": "How much?", "answer": "1,500"},
        hi={"question": "कितना?", "answer": "1,500"},
        mr={"question": "किती?", "answer": "1,500"},
    )
    searched, given = rank_all(FakeStore(), [amount, UNANSWERABLE], [RIGHT, WRONG])

    assert [ranking.right for ranking in searched["hybrid"]] == [[False, True]] * 3
    assert [ranking.right for ranking in searched["keyword"]] == [[False]] * 3
    # the passage is in Hindi
    assert [ranking.same_language for ranking in given] == [False, True, False]
    assert misses(given) == [
        "amount (en): How much?",
        "amount (hi): कितना?",
        "amount (mr): किती?",
    ]


def test_three_wordings_of_a_fact_count_once() -> None:
    facts: list[Fact] = [fact(), fact(id="other")]
    searched, _ = rank_all(FakeStore(), facts, [RIGHT, WRONG])

    assert per_fact(searched["hybrid"], SCORES["MRR@10"]) == [0.5, 0.5]


def test_report_compares_searches_on_the_same_questions() -> None:
    searched, given = rank_all(FakeStore(), [fact()], [RIGHT, WRONG])

    text = report(searched, given)

    assert "3 questions on 1 facts" in text
    assert "| hybrid | -1.00 [-1.00, -1.00] | +0.00 [+0.00, +0.00] |" in text
    assert "rules added: 0.00" in text
