from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ingestion.pib.models import Language


@dataclass(frozen=True)
class Word:
    """A word and its box on the page image, in pixels."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 100.0
    line: tuple[int, ...] = ()


class PdfPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int
    method: Literal["embedded", "ocr"]
    text: str
    # numbers where OCR and the embedded text agreed, or where the embedded one was used
    numbers_confirmed: int = 0
    numbers_repaired: int = 0
    # numbers a person should compare with the page
    needs_review: list[str] = []


class PdfDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_name: str
    sha256: str
    language: Language
    source_url: str | None
    pages: list[PdfPage]
