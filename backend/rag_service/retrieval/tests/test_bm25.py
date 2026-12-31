import pytest

from backend.rag_service.retrieval.bm25 import document_vector, query_vector, tokenize


def test_devanagari_words_stay_whole() -> None:
    assert tokenize("किसानों को मिलेगा।") == ["किसानों", "को", "मिलेगा"]


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("गाँव", "गांव"),
        ("सड़क", "सड\u093cक"),
        ("क़िस्त", "किस्त"),
        ("6,000", "६०००"),
        ("PM-KISAN", "pm kisan"),
        ("शेतकर्\u200dयांना", "शेतकर्यांना"),
    ],
)
def test_spelling_variants_match(one: str, other: str) -> None:
    assert tokenize(one) == tokenize(other)


def test_common_english_words_are_ignored() -> None:
    assert tokenize("Which documents are needed for the scheme?") == ["documents", "scheme"]


def test_repeated_words_weigh_more_but_less_each_time() -> None:
    def weight(count: int) -> float:
        return document_vector(["किसान"] * count, average_length=count).values[0]

    assert weight(1) < weight(2) < weight(10) < 2.2
    assert weight(2) - weight(1) > weight(10) - weight(9)


def test_a_match_in_a_short_text_weighs_more() -> None:
    short = document_vector(["pension", "a"], average_length=10).values[0]
    long = document_vector(["pension", *"abcdefghijklmnopqrs"], average_length=10).values[0]

    assert short > long


def test_query_words_point_to_the_same_places_as_document_words() -> None:
    document = document_vector(tokenize("पेंशन योजना"), average_length=2)

    assert query_vector("योजना योजना पेंशन").indices == sorted(document.indices)
