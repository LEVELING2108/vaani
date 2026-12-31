"""Text cleaning shared by every source."""

import re
import unicodedata

# zero width space, byte order mark and soft hyphen. The zero width joiners stay,
# because Hindi and Marathi spelling uses them.
INVISIBLE = re.compile("[\u200b\ufeff\u00ad]")


def clean_line(text: str) -> str:
    """Normalise Unicode, drop invisible characters and collapse whitespace."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()
