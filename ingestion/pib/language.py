"""Works out the language of a release from its words.

PIB's own html lang attribute cannot be used: it can say "en" on a Marathi page.
"""

import re

from ingestion.pib.models import Language

# common words that appear in one of the two languages but rarely in the other
HINDI_WORDS = frozenset({"है", "हैं", "के", "का", "को", "में", "से", "और", "लिए", "था", "थी", "थे"})
MARATHI_WORDS = frozenset(
    {
        "आहे",
        "आहेत",
        "आणि",
        "हे",
        "तसेच",
        "यांनी",
        "यांच्या",
        "करण्यात",
        "असून",
        "झाली",
        "झाले",
        "केली",
        "केले",
        "आले",
        "त्यामुळे",
    }
)


def detect_language(text: str) -> Language | None:
    """Return en, hi or mr, or None when the text is clearly none of them."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return None
    if sum(char.isascii() for char in letters) / len(letters) > 0.8:
        return "en"

    words = re.findall(r"[\u0900-\u0963]+", text)
    hindi = sum(word in HINDI_WORDS for word in words)
    marathi = sum(word in MARATHI_WORDS for word in words)
    # a clear winner is needed, so other Devanagari languages are not guessed as one of ours
    if hindi > 2 * marathi:
        return "hi"
    if marathi > 2 * hindi:
        return "mr"
    return None
