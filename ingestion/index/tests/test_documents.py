from datetime import date
from pathlib import Path

import pytest

from ingestion.index.documents import load_documents
from ingestion.pdf.models import PdfDocument, PdfPage

RELEASE = """{"release_id": 7, "language": "mr", "title": "शीर्षक", "subtitle": null,
"ministry": null, "published_at": "2024-02-29T19:23:00+05:30", "text": "मजकूर\\nAnnexure\\n1 | 2",
"translations": {}, "source_url": "https://pib.example/7"}"""


def manifest(tmp_path: Path, text: str) -> Path:
    (tmp_path / "pib").mkdir(exist_ok=True)
    (tmp_path / "pib" / "7.json").write_text(RELEASE, encoding="utf-8")
    path = tmp_path / "documents.toml"
    path.write_text(text, encoding="utf-8")
    return path


ENTRY = '[[document]]\nid = "a"\nfile = "pib/7.json"\nscheme = "S"\n'


def test_release_brings_its_own_title_and_link(tmp_path: Path) -> None:
    document = load_documents(manifest(tmp_path, ENTRY), tmp_path)[0]

    assert (document.title, document.language) == ("शीर्षक", "mr")
    assert document.source_url == "https://pib.example/7"
    assert document.published == date(2024, 2, 29)


def test_text_after_the_stop_line_is_left_out(tmp_path: Path) -> None:
    document = load_documents(manifest(tmp_path, ENTRY + 'stop_at = "Annexure"\n'), tmp_path)[0]

    assert document.pages[0].text == "मजकूर"


def test_stop_line_that_is_not_there_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no line"):
        load_documents(manifest(tmp_path, ENTRY + 'stop_at = "Annex"\n'), tmp_path)


PDF_ENTRY = (
    '[[document]]\nid = "a"\nfile = "pdf/a.json"\nscheme = "S"\n'
    'title = "T"\nsource_url = "u"\npublished = 2025-10-28\n'
)


def pdf_manifest(tmp_path: Path, text: str) -> Path:
    pages = [PdfPage(number=number, method="ocr", text=f"page {number}") for number in range(1, 5)]
    pdf = PdfDocument(file_name="a.pdf", sha256="0", language="mr", source_url=None, pages=pages)
    (tmp_path / "pdf").mkdir()
    (tmp_path / "pdf" / "a.json").write_text(pdf.model_dump_json(), encoding="utf-8")
    return manifest(tmp_path, text)


def test_skipped_pages_are_left_out_and_the_others_keep_their_number(tmp_path: Path) -> None:
    path = pdf_manifest(tmp_path, PDF_ENTRY + "skip_pages = [2, 3]\n")

    assert [page.number for page in load_documents(path, tmp_path)[0].pages] == [1, 4]


@pytest.mark.parametrize("pages", ["[3, 5]", "[3, 2]", "[1, 4]"])
def test_pages_that_cannot_be_skipped_are_an_error(tmp_path: Path, pages: str) -> None:
    path = pdf_manifest(tmp_path, PDF_ENTRY + f"skip_pages = {pages}\n")

    with pytest.raises(ValueError, match="to skip"):
        load_documents(path, tmp_path)


def test_a_press_release_has_no_pages_to_skip(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only works for PDFs"):
        load_documents(manifest(tmp_path, ENTRY + "skip_pages = [1, 1]\n"), tmp_path)


@pytest.mark.parametrize("kind", ["release", "pdf"])
def test_a_note_reaches_the_document(tmp_path: Path, kind: str) -> None:
    note = 'note = "S is also called T"\n'
    if kind == "pdf":
        path = pdf_manifest(tmp_path, PDF_ENTRY + note)
    else:
        path = manifest(tmp_path, ENTRY + note)

    assert load_documents(path, tmp_path)[0].note == "S is also called T"


def test_repeated_id_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="twice"):
        load_documents(manifest(tmp_path, ENTRY + ENTRY), tmp_path)


def test_project_manifest_is_valid() -> None:
    import tomllib

    from ingestion.index.documents import ManifestEntry

    rows = tomllib.loads(Path("ingestion/documents.toml").read_text("utf-8"))["document"]
    entries = [ManifestEntry.model_validate(row) for row in rows]

    assert all(
        e.file.startswith("pib/") or (e.title and e.source_url and e.published) for e in entries
    )
