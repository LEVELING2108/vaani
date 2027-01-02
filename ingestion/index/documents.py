"""Loads the documents listed in documents.toml."""

import tomllib
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ingestion.pdf.models import PdfDocument
from ingestion.pib.models import Language, Release


class Page(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int
    text: str
    # how many numbers on the page could not be checked
    numbers_to_review: int = 0


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    scheme: str
    language: Language
    source_url: str
    published: date
    eligibility_rules: bool = False
    note: str | None = None
    pages: list[Page]


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    file: str
    scheme: str
    title: str | None = None
    source_url: str | None = None
    published: date | None = None
    # leave out everything from this line on, such as tables of state budgets
    stop_at: str | None = None
    # first and last page of a part of a PDF to leave out, such as drawn tables that OCR
    # cannot read: they answer nothing, but still match questions about the scheme
    skip_pages: tuple[int, int] | None = None
    # holds the official list of who can and cannot get the benefit
    eligibility_rules: bool = False
    # shown to the language model with every passage. Only for what the document says itself,
    # but not in each passage, such as which schemes a common name stands for
    note: str | None = None


def load_documents(manifest: Path, processed_dir: Path) -> list[Document]:
    with manifest.open("rb") as file:
        entries = [ManifestEntry.model_validate(row) for row in tomllib.load(file)["document"]]
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError(f"{manifest} has the same document id twice")
    return [_load(entry, processed_dir) for entry in entries]


def _load(entry: ManifestEntry, processed_dir: Path) -> Document:
    content = (processed_dir / entry.file).read_text(encoding="utf-8")

    if entry.file.startswith("pib/"):
        if entry.skip_pages is not None:
            raise ValueError(f"document {entry.id}: skip_pages only works for PDFs")
        release = Release.model_validate_json(content)
        return Document(
            id=entry.id,
            title=entry.title or release.title,
            scheme=entry.scheme,
            language=release.language,
            source_url=release.source_url,
            published=release.published_at.date(),
            eligibility_rules=entry.eligibility_rules,
            note=entry.note,
            pages=[Page(number=1, text=_text_before(release.text, entry.stop_at))],
        )

    if entry.title is None or entry.source_url is None or entry.published is None:
        raise ValueError(f"document {entry.id} needs a title, source_url and published date")
    if entry.stop_at is not None:
        raise ValueError(f"document {entry.id}: stop_at only works for press releases")
    pdf = PdfDocument.model_validate_json(content)
    skipped = _skipped(entry, pdf)
    return Document(
        id=entry.id,
        title=entry.title,
        scheme=entry.scheme,
        language=pdf.language,
        source_url=entry.source_url,
        published=entry.published,
        eligibility_rules=entry.eligibility_rules,
        note=entry.note,
        pages=[
            Page(number=page.number, text=page.text, numbers_to_review=len(page.needs_review))
            for page in pdf.pages
            if page.number not in skipped
        ],
    )


def _skipped(entry: ManifestEntry, pdf: PdfDocument) -> set[int]:
    if entry.skip_pages is None:
        return set()
    first, last = entry.skip_pages
    skipped = set(range(first, last + 1))
    if not skipped or not skipped < {page.number for page in pdf.pages}:
        raise ValueError(f"document {entry.id} has no pages {first} to {last} to skip")
    return skipped


def _text_before(text: str, stop_at: str | None) -> str:
    if stop_at is None:
        return text
    lines = text.split("\n")
    if stop_at not in lines:
        raise ValueError(f"no line is exactly {stop_at!r}")
    return "\n".join(lines[: lines.index(stop_at)])
