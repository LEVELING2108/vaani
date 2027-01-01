from datetime import date
from pathlib import Path

import pytest

from ingestion.index.documents import load_documents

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
