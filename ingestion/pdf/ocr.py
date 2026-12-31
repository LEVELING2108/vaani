"""Runs Tesseract on a page image."""

import csv
import io
import os
import subprocess

from ingestion.pdf.models import Word
from ingestion.pib.models import Language

# English is added because Hindi and Marathi documents contain names such as DBT
TESSERACT_LANGUAGES: dict[Language, str] = {"en": "eng", "hi": "hin+eng", "mr": "mar+eng"}


class OcrError(RuntimeError):
    """Tesseract is missing or failed."""


def read_words(png: bytes, language: Language) -> list[Word]:
    """Return the words on the image in reading order."""
    command = ["tesseract", "stdin", "stdout", "-l", TESSERACT_LANGUAGES[language], "tsv"]
    try:
        result = subprocess.run(
            command,
            input=png,
            capture_output=True,
            check=True,
            timeout=120,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except FileNotFoundError as error:
        raise OcrError("tesseract is not installed, use the ingestion container") from error
    except subprocess.CalledProcessError as error:
        raise OcrError(error.stderr.decode(errors="replace").strip()) from error
    return parse_tsv(result.stdout.decode("utf-8"))


def parse_tsv(tsv: str) -> list[Word]:
    words = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip():
            continue
        left, top = float(row["left"]), float(row["top"])
        words.append(
            Word(
                text=row["text"].strip(),
                x0=left,
                y0=top,
                x1=left + float(row["width"]),
                y1=top + float(row["height"]),
                confidence=float(row["conf"]),
                line=(int(row["block_num"]), int(row["par_num"]), int(row["line_num"])),
            )
        )
    return words
