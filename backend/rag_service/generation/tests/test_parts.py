import asyncio
from collections.abc import AsyncIterator
from datetime import date

import pytest

from backend.rag_service.generation.citations import cited_sources, normalise_citations
from backend.rag_service.generation.language import letter_groups, question_language
from backend.rag_service.generation.numbers import unsupported_numbers
from backend.rag_service.generation.prompts import build_messages
from backend.rag_service.generation.stream import clean_stream
from backend.rag_service.generation.tests.fakes import chunk


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How much does PM-KISAN pay?", "en"),
        ("पीएम किसान में परिवार किसे माना जाता है?", "hi"),
        ("फसल बीमा प्रीमियम कितना है", "hi"),
        ("पीएम किसान योजनेत वर्षाला किती रुपये मिळतात?", "mr"),
        ("सामूहिक शेततळ्यासाठी कोण पात्र आहे?", "mr"),
        ("पासपोर्टचे नूतनीकरण कसे करायचे?", "mr"),
        # "का" ends a yes or no question in Marathi, and means "of" in Hindi
        ("मला घर मिळू शकेल का?", "mr"),
        ("तुमचे कार्यालय आज बंद का होते?", "mr"),
        ("किसान योजना का पैसा कब आएगा?", "hi"),
        ("PM-KISAN चा पुढचा हप्ता कधी?", "mr"),
        ("लाभार्थी सूची में नाम कैसे देखें?", "hi"),
        ("शेततळे अनुदान अर्ज", "mr"),
        # a question in one language about a scheme with a name in the other
        ("मुख्यमंत्री माझी लाडकी बहीण योजना के लिए कौन पात्र है?", "hi"),
        ("लाड़ली बहना योजनेचे पैसे कधी येतात? मला हवे आहेत", "mr"),
        ("2026?", "en"),
    ],
)
def test_question_language(question: str, expected: str) -> None:
    assert question_language(question) == expected


def test_letter_groups_do_not_depend_on_how_the_text_was_typed() -> None:
    assert list(letter_groups("\u0938\u095c\u0915")) == list(
        letter_groups("\u0938\u0921\u093c\u0915")
    )
    assert list(letter_groups("दुसर\u094d\u200dया")) == list(letter_groups("दुसर\u094dया"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹1500【1】【2】", "₹1500[1][2]"),
        ("₹1500【2†L1-L3】", "₹1500[2]"),
        ("₹1500 [1, 3]", "₹1500 [1][3]"),
        ("₹1500 [9]", "₹1500 "),
        ("section [a]", "section [a]"),
    ],
)
def test_citations_are_written_one_way(raw: str, expected: str) -> None:
    assert normalise_citations(raw, passages=5) == expected


def test_sources_are_the_cited_passages_only() -> None:
    sources = cited_sources("A [3]. B [1][3].", [chunk("a"), chunk("b"), chunk("c", "Third", 4)])

    assert [(s.number, s.title) for s in sources] == [(1, "Scheme"), (3, "Third")]
    assert [s.has_unchecked_numbers for s in sources] == [False, True]


def test_invented_numbers_are_found() -> None:
    passages = [chunk("दरमहा रु.1500/- व 20,000")]

    assert unsupported_numbers("₹1,500 आणि ₹20000 [1]", passages) == []
    assert unsupported_numbers("₹1,600 मिळतात [1]", passages) == ["1600"]
    assert unsupported_numbers("१५०० रुपये", passages) == []


def test_prompt_numbers_the_passages_and_names_the_language() -> None:
    system, user = build_messages("प्रश्न?", [chunk("first"), chunk("second")], "mr")

    assert "Write in Marathi" in system["content"]
    assert "[1] Scheme (published 27 March 2026)\nfirst\n\n[2] Scheme" in user["content"]


def test_prompt_shows_the_note_of_a_document() -> None:
    passage = chunk("first").model_copy(update={"note": "also called X"})

    user = build_messages("प्रश्न?", [passage, chunk("second")], "mr")[1]["content"]

    assert "[1] Scheme (published 27 March 2026)\nNote: also called X\nfirst\n\n" in user
    assert user.count("Note:") == 1


def test_number_from_the_question_is_not_invented() -> None:
    passages = [chunk("at least 40%")]

    assert unsupported_numbers("50% is above 40% [1]", passages, "I have 50%") == []


def test_publication_date_is_not_an_invented_number() -> None:
    passages = [chunk("मजकूर", published=date(2026, 3, 5))]

    assert unsupported_numbers("5 मार्च 2026 रोजी [1]", passages) == []
    assert unsupported_numbers("05/03/2026 [1]", passages) == []


def run_clean(*pieces: str) -> list[str]:
    async def source() -> AsyncIterator[str]:
        for piece in pieces:
            yield piece

    async def collect() -> list[str]:
        return [text async for text in clean_stream(source(), passages=5)]

    return asyncio.run(collect())


def test_citation_split_over_pieces_arrives_whole() -> None:
    assert run_clean("₹1500 ", "【", "1", "】", ".") == ["₹1500 ", "[1]", "."]


@pytest.mark.parametrize(
    "pieces", [("NO_ANSWER",), ("NO", "_ANS", "WER"), (" NO_ANSWER", ".\n"), ()]
)
def test_no_answer_marker_is_never_shown(pieces: tuple[str, ...]) -> None:
    assert run_clean(*pieces) == []


def test_text_that_only_starts_like_the_marker_is_kept() -> None:
    assert "".join(run_clean("N", "o", ", it is free [1]")) == "No, it is free [1]"


def test_bracket_that_never_closes_is_not_lost() -> None:
    assert "".join(run_clean("see ", "[1", " and more text that goes on")) == (
        "see [1 and more text that goes on"
    )
