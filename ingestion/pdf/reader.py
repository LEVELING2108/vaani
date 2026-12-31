"""Turns a PDF file into clean text, page by page."""

import hashlib
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import pymupdf

from ingestion.pdf.models import PdfDocument, PdfPage, Word
from ingestion.pdf.numbers import repair_numbers
from ingestion.pdf.ocr import read_words
from ingestion.pib.models import Language
from ingestion.text import clean_line

DPI = 300
OcrFunction = Callable[[bytes, Language], list[Word]]


class NotAPdfError(ValueError):
    """The file is something else, often an error page saved with a .pdf name."""


def read_pdf(
    path: Path,
    language: Language,
    source_url: str | None = None,
    run_ocr: OcrFunction = read_words,
    workers: int = 4,
) -> PdfDocument:
    """Read every page. Hindi and Marathi always use OCR, because their embedded text is unsafe."""
    content = path.read_bytes()
    if not content.startswith(b"%PDF-"):
        raise NotAPdfError(f"{path.name} is not a PDF")

    # PyMuPDF is not thread safe, so only the OCR runs in parallel
    with (
        pymupdf.open(stream=content, filetype="pdf") as document,
        ThreadPoolExecutor(workers) as pool,
    ):
        pending = []
        for index, page in enumerate(document):
            embedded = _embedded_words(page)
            if language == "en" and embedded:
                text = _clean_lines(page.get_text())
                pending.append(pool.submit(PdfPage, number=index + 1, method="embedded", text=text))
            else:
                png = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY).tobytes("png")
                pending.append(pool.submit(_ocr_page, index + 1, png, embedded, language, run_ocr))
        pages = [task.result() for task in pending]

    return PdfDocument(
        file_name=path.name,
        sha256=hashlib.sha256(content).hexdigest(),
        language=language,
        source_url=source_url,
        pages=pages,
    )


def _ocr_page(
    number: int, png: bytes, embedded: list[Word], language: Language, run_ocr: OcrFunction
) -> PdfPage:
    words, report = repair_numbers(run_ocr(png, language), embedded)
    lines = [
        " ".join(word.text for word in line) for _, line in groupby(words, key=lambda w: w.line)
    ]
    return PdfPage(
        number=number,
        method="ocr",
        text=_clean_lines("\n".join(lines)),
        numbers_confirmed=report.confirmed,
        numbers_repaired=report.repaired,
        needs_review=report.needs_review,
    )


def _embedded_words(page: pymupdf.Page) -> list[Word]:
    """The PDF's own words, with boxes scaled to match the page image."""
    to_image = page.rotation_matrix * pymupdf.Matrix(DPI / 72, DPI / 72)
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        box = pymupdf.Rect(x0, y0, x1, y1) * to_image
        words.append(Word(text=text, x0=box.x0, y0=box.y0, x1=box.x1, y1=box.y1))
    return words


def _clean_lines(text: str) -> str:
    lines = [clean_line(line) for line in text.split("\n")]
    # skip lines of stray marks that OCR makes from borders and stamps
    return "\n".join(line for line in lines if re.search(r"\w", line))
