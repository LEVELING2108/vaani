import pytest

from ingestion.pib.parser import ReleaseParseError, clean_line, parse_release
from ingestion.pib.tests.pages import MISSING_PAGE, release_page


def body_text(body: str) -> str:
    return parse_release(release_page(body=body), 101).text


def test_reads_all_fields() -> None:
    release = parse_release(release_page(), 101)

    assert release.language == "hi"
    assert release.title == "पीएम-किसान के पात्रता मानदंड"
    assert release.subtitle is None
    assert release.ministry == "कृषि एवं किसान कल्याण मंत्रालय"
    assert release.published_at.isoformat() == "2025-07-22T18:06:00+05:30"
    assert release.source_url.endswith("PRID=101")


def test_keeps_numbers_and_drops_the_footer() -> None:
    assert parse_release(release_page(), 101).text == (
        "योजना के अंतर्गत प्रति वर्ष 6,000 रुपये का लाभ दिया जाता है।\nयह फरवरी 2019 में शुरू हुई।"
    )


def test_translations_keep_only_our_languages() -> None:
    assert parse_release(release_page(), 101).translations == {"en": 100, "mr": 103}


@pytest.mark.parametrize(
    "footer",
    [
        "<p>SK/SS/SM</p>",
        "<p>एमजी / एआर / आरपी / एमकेएस /</p>",
        "<p>S.Kane/S.Chitnis/P.Malandkar</p><p>फॉलो करा: @PIBMumbai /pibmumbai</p>",
    ],
)
def test_removes_real_footer_styles(footer: str) -> None:
    assert body_text(f"<p>मुख्य मजकूर.</p><p>***</p>{footer}") == "मुख्य मजकूर."


@pytest.mark.parametrize(
    "last_line",
    ["अर्ज https://pmkisan.gov.in/ वर करा.", "वर्ष 2024/25", "पात्र महिला/पुरुष अर्जदार यांनी अर्ज करावा."],
)
def test_keeps_a_last_line_that_only_looks_like_a_footer(last_line: str) -> None:
    assert body_text(f"<p>मजकूर.</p><p>{last_line}</p>").endswith(last_line)


def test_tables_become_one_line_per_row() -> None:
    table = (
        "<table><tr><th><p>वर्ष</p></th><th><p>रक्कम</p></th></tr>"
        "<tr><td>2024</td><td>₹6,000</td></tr></table>"
    )
    assert body_text(table) == "वर्ष | रक्कम\n2024 | ₹6,000"


def test_lists_and_line_breaks() -> None:
    assert body_text("<ul><li>आधार</li><li>बैंक खाता</li></ul><p>एक<br/>दो</p>") == (
        "- आधार\n- बैंक खाता\nएक\nदो"
    )


def test_clean_line_keeps_joiners_that_marathi_spelling_needs() -> None:
    assert clean_line("शेतकर्\u200dयांना\u200b \u00a0 लाभ") == "शेतकर्\u200dयांना लाभ"


@pytest.mark.parametrize(
    ("page", "message"),
    [
        (MISSING_PAGE, "no release body"),
        (release_page(release_id=555), "different release id"),
        (release_page(lang="ur"), "unsupported language"),
        (release_page(date="Posted On:"), "no publication date"),
        (release_page(body="<p>*****</p>"), "empty title or text"),
    ],
)
def test_rejects_pages_we_cannot_use(page: str, message: str) -> None:
    with pytest.raises(ReleaseParseError, match=message):
        parse_release(page, 101)
