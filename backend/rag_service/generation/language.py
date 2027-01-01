"""Guesses the language of a question, which is often too short for other methods."""

import re
from typing import Literal

Language = Literal["en", "hi", "mr"]

LANGUAGE_NAMES: dict[Language, str] = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

# question words and endings that Hindi does not use
MARATHI_WORDS = frozenset(
    {
        "काय", "किती", "कधी", "कसे", "कसा", "कशी", "कुठे", "कोण", "कोणाला", "कोणते", "कोणती",
        "आहे", "आहेत", "आणि", "मिळते", "मिळतात", "मिळेल", "साठी", "करावा", "करायचे", "माझ्या",
    }
)  # fmt: skip
HINDI_WORDS = frozenset(
    {
        "क्या", "कितना", "कितने", "कितनी", "कब", "कैसे", "कैसा", "कहाँ", "कहां", "कौन", "किसे",
        "है", "हैं", "और", "मिलता", "मिलते", "मिलती", "मिलेगा", "के", "का", "को", "में", "लिए",
    }
)  # fmt: skip
MARATHI_ENDINGS = ("साठी", "च्या", "मध्ये", "ांना", "ेत", "ांचा", "ांची")


def question_language(question: str) -> Language:
    words = re.findall(r"[\u0900-\u0963]+", question)
    if not words:
        return "en"
    hindi = sum(word in HINDI_WORDS for word in words)
    marathi = sum(word in MARATHI_WORDS or word.endswith(MARATHI_ENDINGS) for word in words)
    # ळ is common in Marathi and almost absent from Hindi
    marathi += sum("ळ" in word for word in words)
    return "mr" if marathi > hindi else "hi"
