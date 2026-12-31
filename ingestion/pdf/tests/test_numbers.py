"""The number pairs here were seen in real Hindi and Marathi government PDFs."""

import pytest

from ingestion.pdf.models import Word
from ingestion.pdf.numbers import NumberReport, repair_numbers


def word(text: str, confidence: float = 90, x0: float = 0, x1: float = 100) -> Word:
    return Word(text, x0=x0, y0=0, x1=x1, y1=20, confidence=confidence)


def repair(ocr: str, embedded: str, confidence: float = 0) -> tuple[str, NumberReport]:
    words, report = repair_numbers([word(ocr, confidence)], [word(embedded)])
    return " ".join(w.text for w in words), report


@pytest.mark.parametrize(
    ("ocr", "embedded"),
    [
        ("04.02.2049", "01.02.2019"),
        ("5.75", "15.75"),
        ("202]", "2021"),
        ("₹.20", "₹1.20"),
        ("90:0", "90:10"),
        ("२०२२३", "२०२३"),
    ],
)
def test_embedded_number_wins_when_the_digit_style_matches(ocr: str, embedded: str) -> None:
    text, report = repair(ocr, embedded)

    assert text == embedded.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    assert (report.repaired, report.needs_review) == (1, [])


def test_number_inside_a_word_is_repaired_without_touching_the_letters() -> None:
    text, report = repair("कांगड़ा:438;", "कांगड़ा:1438;")

    assert text == "कांगड़ा:1438;"
    assert report.repaired == 1


@pytest.mark.parametrize(("ocr", "embedded"), [("की", "क5"), ("लिए", "3लए"), ("पुष्टि", "पुि7ट")])
def test_digit_standing_for_a_letter_is_never_copied(ocr: str, embedded: str) -> None:
    text, report = repair(ocr, embedded)

    assert text == ocr
    assert report == NumberReport()


def test_unit_with_a_digit_does_not_hide_the_number() -> None:
    text, _ = repair("90/20/24/30/...m3/hr", "10/20/25/30/...m3/hr")

    assert text == "10/20/25/30/...m3/hr"


def test_links_are_taken_from_the_pdf() -> None:
    link = "https://www.pib.gov.in/PressNoteDetails.aspx?NoteId=155010"

    text, _ = repair("https://www.pib.gov.in/PressNoteDetails.aspx?Noteld=550I0", link)

    assert text == link


def test_clear_ocr_wins_when_the_font_stores_other_digits() -> None:
    text, report = repair("(व्यय-१४", "(वयय-10", confidence=92)

    assert text == "(व्यय-14"
    assert report.needs_review == ["PDF 10, OCR 14, used OCR"]


def test_stored_zero_is_flagged_when_the_page_font_swaps_digits() -> None:
    ocr = [word("२०२३", x0=0, x1=40), word("90", x0=60, x1=100)]
    embedded = [word("2023", x0=0, x1=40), word("10", x0=60, x1=100)]

    words, report = repair_numbers(ocr, embedded)

    assert [w.text for w in words] == ["2023", "10"]
    assert report.needs_review == ["PDF 10, OCR 90, used PDF"]


def test_unclear_ocr_loses_but_is_flagged() -> None:
    text, report = repair("प्र.क्र.६६२/", "प्र.क्र.62/", confidence=26)

    assert text == "प्र.क्र.62/"
    assert report.needs_review == ["PDF 62, OCR 662, used PDF"]


def test_same_number_in_different_digits_is_confirmed_and_written_in_ascii() -> None:
    text, report = repair("२०२४", "2024")

    assert text == "2024"
    assert report.confirmed == 1


def test_numbers_seen_by_only_one_source_are_flagged() -> None:
    ocr = [word("योजना", x0=0, x1=50), word("48", x0=60, x1=80)]
    embedded = [word("योजना", x0=0, x1=50), word("75", x0=200, x1=220)]

    words, report = repair_numbers(ocr, embedded)

    assert [w.text for w in words] == ["योजना", "48"]
    assert report.needs_review == ["OCR missed 75", "only OCR shows 48"]


def test_number_joined_to_its_unit_by_ocr_is_confirmed() -> None:
    text, report = repair("20cm", "20")

    assert text == "20cm"
    assert (report.confirmed, report.needs_review) == (1, [])


def test_two_embedded_numbers_joined_by_ocr_are_confirmed() -> None:
    embedded = [word("2.5", x0=0, x1=40), word("0.5", x0=60, x1=100)]

    words, report = repair_numbers([word("2.5+0.5")], embedded)

    assert [w.text for w in words] == ["2.5+0.5"]
    assert (report.confirmed, report.needs_review) == (2, [])


def test_stamped_text_over_a_date_does_not_shorten_it() -> None:
    embedded = [word("30/04/2026"), word("04", x0=30, x1=60), word("2026")]

    words, report = repair_numbers([word("३०/०४/२०२६")], embedded)

    assert [w.text for w in words] == ["30/04/2026"]
    assert len(report.needs_review) == 1


def test_number_split_by_ocr_becomes_one_word() -> None:
    ocr = [word("205", x0=0, x1=45), word("-6", x0=50, x1=100)]

    words, _ = repair_numbers(ocr, [word("2015-16")])

    assert [w.text for w in words] == ["2015-16"]
