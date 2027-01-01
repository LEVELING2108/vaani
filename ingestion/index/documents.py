"""Loads the documents listed in documents.toml."""

import tomllib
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
    pages: list[Page]


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    file: str
    scheme: str
    title: str | None = None
    source_url: str | None = None


def load_documents(manifest: Path, processed_dir: Path) -> list[Document]:
    with manifest.open("rb") as file:
        entries = [ManifestEntry.model_validate(row) for row in tomllib.load(file)["document"]]
    if len({entry.id for entry in entries}) != len(entries):
        raise ValueError(f"{manifest} has the same document id twice")
    return [_load(entry, processed_dir) for entry in entries]


def _load(entry: ManifestEntry, processed_dir: Path) -> Document:
    content = (processed_dir / entry.file).read_text(encoding="utf-8")

    if entry.file.startswith("pib/"):
        release = Release.model_validate_json(content)
        return Document(
            id=entry.id,
            title=entry.title or release.title,
            scheme=entry.scheme,
            language=release.language,
            source_url=release.source_url,
            pages=[Page(number=1, text=release.text)],
        )

    if entry.title is None or entry.source_url is None:
        raise ValueError(f"document {entry.id} needs a title and a source_url")
    pdf = PdfDocument.model_validate_json(content)
    return Document(
        id=entry.id,
        title=entry.title,
        scheme=entry.scheme,
        language=pdf.language,
        source_url=entry.source_url,
        pages=[
            Page(number=page.number, text=page.text, numbers_to_review=len(page.needs_review))
            for page in pdf.pages
        ],
    )
