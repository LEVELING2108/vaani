"""Turns the HTML of a PIB release page into a Release."""

import re
import unicodedata
from datetime import datetime, timedelta, timezone

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString

from ingestion.pib.models import Language, Release

IST = timezone(timedelta(hours=5, minutes=30))
RELEASE_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID={release_id}"

LANGUAGE_CODES: dict[str, Language] = {"en": "en", "hi": "hi", "mr": "mr"}
LANGUAGE_LABELS: dict[str, Language] = {
    "English": "en",
    "Hindi": "hi",
    "हिन्दी": "hi",
    "Marathi": "mr",
    "मराठी": "mr",
}

BLOCK_TAGS = ["p", "div", "li", "ul", "ol", "table", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]
DATE_PATTERN = re.compile(r"\d{1,2} [A-Z]{3} \d{4} \d{1,2}:\d{2}[AP]M")
# zero width space, byte order mark and soft hyphen. The zero width joiners stay,
# because Hindi and Marathi spelling uses them.
INVISIBLE = re.compile("[\u200b\ufeff\u00ad]")


class ReleaseParseError(ValueError):
    """The page is not a release we can use."""


def parse_release(html: str, release_id: int) -> Release:
    """Read one release page. Raises ReleaseParseError if it is missing or not en, hi or mr."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.find(id="pibReleaseBody")
    if body is None:
        # PIB answers 200 OK for releases that do not exist
        raise ReleaseParseError(f"release {release_id}: page has no release body")

    shown_id = re.search(r"\d+", _text_of(soup, "ReleaseId") or "")
    if shown_id is None or int(shown_id.group()) != release_id:
        raise ReleaseParseError(f"release {release_id}: page shows a different release id")

    lang_attribute = str(soup.html.get("lang", "")) if soup.html else ""
    language = LANGUAGE_CODES.get(lang_attribute)
    if language is None:
        raise ReleaseParseError(f"release {release_id}: unsupported language {lang_attribute!r}")

    title = _text_of(soup, "Titleh2")
    text = _body_text(body)
    if not title or not text:
        raise ReleaseParseError(f"release {release_id}: empty title or text")

    return Release(
        release_id=release_id,
        language=language,
        title=title,
        subtitle=_text_of(soup, "Subtitleh3"),
        ministry=_text_of(soup, "MinistryName"),
        published_at=_published_at(soup, release_id),
        text=text,
        translations=_translations(soup),
        source_url=RELEASE_URL.format(release_id=release_id),
    )


def clean_line(text: str) -> str:
    """Normalise Unicode, drop invisible characters and collapse whitespace."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()


def _text_of(soup: BeautifulSoup, element_id: str) -> str | None:
    element = soup.find(id=element_id)
    return (clean_line(element.get_text()) or None) if element else None


def _published_at(soup: BeautifulSoup, release_id: int) -> datetime:
    match = DATE_PATTERN.search(_text_of(soup, "PrDateTime") or "")
    if match is None:
        raise ReleaseParseError(f"release {release_id}: no publication date")
    return datetime.strptime(match.group(), "%d %b %Y %I:%M%p").replace(tzinfo=IST)


def _translations(soup: BeautifulSoup) -> dict[Language, int]:
    found: dict[Language, int] = {}
    for link in soup.select(".ReleaseLang a[href]"):
        language = LANGUAGE_LABELS.get(clean_line(link.get_text()))
        linked_id = re.search(r"PRID=(\d+)", str(link["href"]), re.IGNORECASE)
        if language and linked_id:
            found[language] = int(linked_id.group(1))
    return found


def _body_text(body: Tag) -> str:
    """One line per paragraph, list item or table row, without the closing credits."""
    for tag in body.find_all(["script", "style"]):
        tag.decompose()
    # line breaks in the HTML source mean nothing, so flatten them before adding our own
    for node in body.find_all(string=True):
        node.replace_with(NavigableString(re.sub(r"\s+", " ", node)))
    for cell in body.find_all(["td", "th"]):
        content = clean_line(cell.get_text(" "))
        cell.clear()
        cell.append(content)
        if cell.find_next_sibling(["td", "th"]):
            cell.append(" | ")
    for tag in body.find_all("br"):
        tag.replace_with("\n")
    for tag in body.find_all("li"):
        tag.insert(0, "- ")
    for tag in body.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")

    lines = [clean_line(line) for line in body.get_text().split("\n")]
    # skip blank lines and separators such as *****
    lines = [line for line in lines if re.search(r"\w", line)]
    while lines and _is_credit(lines[-1]):
        lines.pop()
    return "\n".join(lines)


def _is_credit(line: str) -> bool:
    """True for staff initials such as SK/SS/SM and for PIB's social media links."""
    if "pibmumbai" in line.lower():
        return True
    parts = [part.strip() for part in line.split("/")]
    return (
        len(parts) > 1
        and "://" not in line
        and not re.search(r"\d", line)
        and all(len(part) <= 20 and len(part.split()) <= 2 for part in parts)
    )
