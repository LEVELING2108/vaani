"""Corrects numbers in OCR output using the text embedded in the PDF.

Neither source is right every time:
- OCR misreads digits, most often 1, so 01.02.2019 becomes 04.02.2049.
- Embedded text can use a digit in place of a letter, and some Marathi fonts store
  the digit four as 0.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace

from ingestion.pdf.models import Word

NUMBER = re.compile(r"\d+(?:[.,/:\-]\d+)*")
TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
CONFIDENT = 80.0


@dataclass
class NumberReport:
    confirmed: int = 0
    repaired: int = 0
    needs_review: list[str] = field(default_factory=list)


def ascii_digits(text: str) -> str:
    return text.translate(TO_ASCII)


def real_numbers(text: str) -> list[re.Match[str]]:
    """Numbers in the text, skipping digits that touch a letter and may stand for one."""
    return [
        match
        for match in NUMBER.finditer(text)
        if not _is_letter(text[: match.start()][-1:]) and not _is_letter(text[match.end() :][:1])
    ]


def repair_numbers(ocr: list[Word], embedded: list[Word]) -> tuple[list[Word], NumberReport]:
    """Return the OCR words with corrected numbers, all written with the digits 0 to 9."""
    report = NumberReport()
    texts: dict[int, str] = {}
    # embedded words with a number, by the OCR words found in the same place
    pairs: list[tuple[Word, list[int]]] = []
    claims: Counter[int] = Counter()

    for source in embedded:
        if not real_numbers(source.text):
            continue
        matches = [index for index, word in enumerate(ocr) if _same_place(word, source)]
        if matches:
            pairs.append((source, matches))
            claims.update(matches)
        else:
            report.needs_review.append(f"OCR missed {ascii_digits(source.text)}")

    # the page shows Devanagari digits that the PDF stores as 0 to 9, so a stored 0 may be a four
    swapped_font = any(
        _other_digit_style(source.text, ocr[index].text) and _agree(source.text, ocr[index].text)
        for source, matches in pairs
        for index in matches
    )

    shared: dict[tuple[int, ...], list[Word]] = {}
    for source, matches in pairs:
        if any(claims[index] > 1 for index in matches):
            shared.setdefault(tuple(matches), []).append(source)
        else:
            _repair_word(ocr, matches, source, texts, report, swapped_font)
    for shared_matches, sources in shared.items():
        _compare_shared(ocr, shared_matches, sources, report)

    for index, word in enumerate(ocr):
        if index not in claims and re.search(r"\d", word.text):
            report.needs_review.append(f"only OCR shows {ascii_digits(word.text)}")

    repaired = [
        replace(word, text=ascii_digits(texts.get(index, word.text)))
        for index, word in enumerate(ocr)
    ]
    return [word for word in repaired if word.text], report


def _compare_shared(
    ocr: list[Word], matches: tuple[int, ...], sources: list[Word], report: NumberReport
) -> None:
    """Check OCR words covered by several embedded words, such as 2.5+0.5 or stamped text.

    It is not clear which part belongs to which, so the OCR text is never changed here.
    """
    seen = " ".join(ocr[index].text for index in matches)
    stored = " ".join(source.text for source in sorted(sources, key=lambda word: word.x0))
    if _agree(stored, seen):
        report.confirmed += len(real_numbers(stored))
    else:
        report.needs_review.append(
            f"PDF {ascii_digits(stored)}, OCR {ascii_digits(seen)}, used OCR"
        )


def _agree(embedded: str, seen: str) -> bool:
    """True when both show the same numbers. OCR may join a number to the next word, as in 20cm."""
    expected = [ascii_digits(match.group()) for match in real_numbers(embedded)]
    return expected in (
        [ascii_digits(match.group()) for match in real_numbers(seen)],
        [ascii_digits(match.group()) for match in NUMBER.finditer(seen)],
    )


def _repair_word(
    ocr: list[Word],
    matches: list[int],
    source: Word,
    texts: dict[int, str],
    report: NumberReport,
    swapped_font: bool,
) -> None:
    """Correct the OCR words that sit in the same place as one embedded word."""
    seen = " ".join(ocr[index].text for index in matches)
    confidence = min(ocr[index].confidence for index in matches)
    expected = real_numbers(source.text)
    found = real_numbers(seen)

    if _agree(source.text, seen):
        report.confirmed += len(expected)
        return

    inside = all(_mostly_inside(ocr[index], source) for index in matches)
    if inside and source.text.startswith(("http", "www.")):
        # links are plain Latin text, which PDFs store correctly
        texts[matches[0]] = source.text
        texts.update(dict.fromkeys(matches[1:], ""))
        report.repaired += 1
        return

    only_number = not any(_is_letter(char) for char in source.text)
    if only_number and inside:
        # the whole word is a number, so its text can be swapped even if OCR saw no digits
        use_ocr = _trust_ocr(source.text, seen, confidence)
        if not use_ocr:
            texts[matches[0]] = source.text
            texts.update(dict.fromkeys(matches[1:], ""))
        _record(source.text, seen, use_ocr, report, swapped_font)
        return

    if len(matches) == 1 and len(found) == len(expected):
        text = seen
        for ours, theirs in reversed(list(zip(found, expected, strict=True))):
            if ascii_digits(ours.group()) == ascii_digits(theirs.group()):
                report.confirmed += 1
                continue
            use_ocr = _trust_ocr(theirs.group(), ours.group(), confidence)
            if not use_ocr:
                text = text[: ours.start()] + theirs.group() + text[ours.end() :]
            _record(theirs.group(), ours.group(), use_ocr, report, swapped_font)
        texts[matches[0]] = text
        return

    report.needs_review.append(f"PDF {ascii_digits(source.text)}, OCR {ascii_digits(seen)}")


def _trust_ocr(embedded: str, seen: str, confidence: float) -> bool:
    """True when the font draws Devanagari digits but stores others, and OCR read it clearly."""
    return (
        _other_digit_style(embedded, seen)
        and confidence >= CONFIDENT
        and _digit_count(embedded) == _digit_count(seen)
    )


def _record(
    embedded: str, seen: str, use_ocr: bool, report: NumberReport, swapped_font: bool
) -> None:
    unsure = _other_digit_style(embedded, seen) or not re.search(r"\d", seen)
    if unsure or (swapped_font and "0" in embedded):
        chosen = "OCR" if use_ocr else "PDF"
        report.needs_review.append(
            f"PDF {ascii_digits(embedded)}, OCR {ascii_digits(seen)}, used {chosen}"
        )
    else:
        report.repaired += 1


def _other_digit_style(embedded: str, seen: str) -> bool:
    return not re.search("[०-९]", embedded) and bool(re.search("[०-९]", seen))


def _digit_count(text: str) -> int:
    return len(re.findall(r"\d", text))


def _is_letter(char: str) -> bool:
    # vowel signs are marks, not letters, in Unicode
    return bool(char) and unicodedata.category(char)[0] in "LM"


def _overlap(first: Word, second: Word) -> float:
    return min(first.x1, second.x1) - max(first.x0, second.x0)


def _same_place(ocr: Word, embedded: Word) -> bool:
    narrower = min(ocr.x1 - ocr.x0, embedded.x1 - embedded.x0)
    same_row = embedded.y0 < (ocr.y0 + ocr.y1) / 2 < embedded.y1
    return same_row and _overlap(ocr, embedded) > 0.4 * narrower


def _mostly_inside(ocr: Word, embedded: Word) -> bool:
    return _overlap(ocr, embedded) >= 0.6 * (ocr.x1 - ocr.x0)
