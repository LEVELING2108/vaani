from datetime import date

from backend.rag_service.retrieval.models import Chunk
from ingestion.index.chunking import chunk_document, split_for_search
from ingestion.index.documents import Document, Page


def count_words(text: str) -> int:
    return len(text.split())


def document(*pages: str, reviews: tuple[int, ...] = ()) -> Document:
    return Document(
        id="doc",
        title="शीर्षक",
        scheme="PM-KISAN",
        language="hi",
        source_url="https://example.org",
        published=date(2026, 3, 19),
        pages=[
            Page(number=i + 1, text=text, numbers_to_review=reviews[i] if reviews else 0)
            for i, text in enumerate(pages)
        ],
    )


def chunks(doc: Document, max_tokens: int = 6, overlap: int = 3) -> list[Chunk]:
    return chunk_document(doc, count_words, max_tokens, overlap)


def test_breaks_between_sentences_and_repeats_the_last_one() -> None:
    result = chunks(document("एक दो तीन। चार पाँच छह। सात आठ नौ।"))

    assert [c.text for c in result] == ["एक दो तीन। चार पाँच छह।", "चार पाँच छह। सात आठ नौ।"]


def test_decimals_and_dates_are_not_sentence_ends() -> None:
    result = chunks(document("राशि 4.95 करोड़ है। तिथि 01.02.2019 है।"), max_tokens=4, overlap=0)

    assert [c.text for c in result] == ["राशि 4.95 करोड़ है।", "तिथि 01.02.2019 है।"]


def test_no_chunk_is_too_long_even_without_punctuation() -> None:
    table = "\n".join(f"पंक्ति {i} | 10 | 20" for i in range(30)) + "\n" + "शब्द " * 40

    result = chunks(document(table), max_tokens=12, overlap=0)

    assert all(count_words(c.text) <= 12 for c in result)
    assert " ".join(c.text for c in result).split() == table.split()


def test_chunk_over_two_pages_keeps_both_page_numbers_and_their_flags() -> None:
    result = chunks(document("एक दो।", "तीन चार।", reviews=(2, 3)))

    assert len(result) == 1
    assert (result[0].first_page, result[0].last_page) == (1, 2)
    assert result[0].numbers_to_review == 5


def test_every_chunk_carries_the_note_and_keeps_its_id() -> None:
    plain = document("एक दो तीन। चार पाँच छह। सात आठ नौ।")
    result = chunks(plain.model_copy(update={"note": "also called X"}))

    assert [c.note for c in result] == ["also called X", "also called X"]
    # the note is not searched, so the saved vectors stay valid
    assert [c.id for c in result] == [c.id for c in chunks(plain)]


def test_ids_stay_the_same_until_the_text_changes() -> None:
    first = chunks(document("एक दो तीन।"))[0].id

    assert chunks(document("एक दो तीन।"))[0].id == first
    assert chunks(document("एक दो चार।"))[0].id != first


def test_empty_pages_make_no_chunks() -> None:
    assert chunks(document("", " \n ")) == []


def test_parts_for_search_overlap_and_cover_everything() -> None:
    text = " ".join(str(number) for number in range(100))

    parts = [part.split() for part in split_for_search(text, count_words, 32)]

    assert all(len(part) <= 32 for part in parts)
    assert all(after[0] in before for before, after in zip(parts, parts[1:], strict=False))
    assert list(dict.fromkeys(word for part in parts for word in part)) == text.split()


def test_short_text_is_one_part() -> None:
    assert split_for_search("एक दो\nतीन", count_words, 32) == ["एक दो तीन"]


def test_a_word_group_over_the_limit_still_becomes_a_part() -> None:
    parts = split_for_search("a b c d e f g h i", count_words, 3)

    assert parts == ["a b c d e f g h", "i"]
