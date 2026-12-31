from pathlib import Path

import pymupdf
import pytest

from ingestion.pdf.models import Word
from ingestion.pdf.ocr import parse_tsv
from ingestion.pdf.reader import NotAPdfError, read_pdf
from ingestion.pib.models import Language


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    """Two pages: one with embedded text, one blank like a scan."""
    path = tmp_path / "scheme.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Paid from 01.02.2019")
    document.new_page()
    document.save(path)
    return path


def fake_ocr(png: bytes, language: Language) -> list[Word]:
    """Reads the same line on every page, with the usual mistake in the date."""
    at = 300 / 72  # points to pixels
    return [
        Word("Paid", 72 * at, 62 * at, 92 * at, 73 * at, 95, (1, 1, 1)),
        Word("04.02.2049", 125 * at, 62 * at, 182 * at, 73 * at, 0, (1, 1, 1)),
        Word("|", 0, 900, 5, 990, 10, (2, 1, 1)),
    ]


def test_hindi_page_uses_ocr_words_and_embedded_numbers(pdf: Path) -> None:
    page = read_pdf(pdf, "hi", run_ocr=fake_ocr).pages[0]

    assert (page.method, page.text) == ("ocr", "Paid 01.02.2019")
    assert (page.numbers_repaired, page.needs_review) == (1, [])


def test_page_without_embedded_text_has_its_numbers_flagged(pdf: Path) -> None:
    page = read_pdf(pdf, "hi", run_ocr=fake_ocr).pages[1]

    assert page.needs_review == ["only OCR shows 04.02.2049"]


def test_english_uses_embedded_text_and_ocr_only_for_scans(pdf: Path) -> None:
    pages = read_pdf(pdf, "en", run_ocr=fake_ocr).pages

    assert [page.method for page in pages] == ["embedded", "ocr"]
    assert pages[0].text == "Paid from 01.02.2019"


def test_error_page_with_a_pdf_name_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "missing.pdf"
    path.write_text("<!DOCTYPE html><title>404</title>")

    with pytest.raises(NotAPdfError):
        read_pdf(path, "hi", run_ocr=fake_ocr)


def test_parse_tsv_keeps_words_and_ignores_layout_rows() -> None:
    header = "level page_num block_num par_num line_num word_num left top width height conf text"
    rows = ["4 1 1 1 2 0 5 5 90 20 -1 ", '5 1 1 1 2 1 10 5 40 20 91.5 "योजना']
    tsv = "\n".join(line.replace(" ", "\t") for line in [header, *rows])

    assert parse_tsv(tsv) == [Word('"योजना', 10, 5, 50, 25, 91.5, (1, 1, 2))]
