"""Works out the language of a question, which is often too short for other methods."""

import json
import re
import unicodedata
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Literal

Language = Literal["en", "hi", "mr"]

LANGUAGE_NAMES: dict[Language, str] = {"en": "English", "hi": "Hindi", "mr": "Marathi"}

# Grammar words that only one of the two languages uses. "का", "की" and "या" are left out:
# they are common in both, with different meanings.
MARATHI_WORDS = frozenset(
    {
        "मी", "मला", "तू", "तुला", "तुम्ही", "तुम्हाला", "आम्ही", "आम्हाला", "त्याला",
        "तिला", "त्यांना", "काय", "किती", "कधी", "केव्हा", "कसे", "कसा", "कशी", "कसं",
        "कुठे", "कुठून", "कोण", "कोणी", "कोणाला", "कोणता", "कोणते", "कोणती", "कोणत्या",
        "कशाला", "आहे", "आहेत", "आहेस", "आहात", "आहोत", "नाही", "नाहीत", "नको", "हवे",
        "हवी", "हवा", "होईल", "असेल", "येईल", "मिळेल", "आणि", "किंवा", "साठी", "मध्ये",
        "चा", "ची", "चे", "च्या",
    }
)  # fmt: skip
HINDI_WORDS = frozenset(
    {
        "मैं", "मैंने", "मुझे", "तुम", "तुम्हें", "आप", "आपको", "हम", "हमें", "यह", "वह",
        "उसे", "इसे", "उन्हें", "क्या", "कितना", "कितने", "कितनी", "कब", "कैसे", "कैसा",
        "कैसी", "कहाँ", "कहां", "कौन", "किसे", "किसी", "किसने", "क्यों", "है", "हैं", "हूँ",
        "हूं", "था", "थे", "नहीं", "चाहिए", "और", "में", "के", "को", "ने", "लिए",
    }
)  # fmt: skip

# made by ml/question_language/train.py
WEIGHTS_FILE = Path(__file__).with_name("language_weights.json")
LONGEST_GROUP = 4
# some keyboards put these invisible characters inside a word
JOINERS = re.compile("[\u200c\u200d]")


def question_language(question: str) -> Language:
    """Hindi and Marathi share an alphabet, so the words themselves have to tell them apart.

    Grammar words come first, because a Hindi question can be about a scheme with a long
    Marathi name. Typical letter groups decide when there are none, as in "शेततळे अनुदान अर्ज".
    """
    words = devanagari_words(question)
    if not words:
        return "en"
    marathi = sum(word in MARATHI_WORDS for word in words)
    hindi = sum(word in HINDI_WORDS for word in words)
    if marathi != hindi:
        return "mr" if marathi > hindi else "hi"
    weights = _weights()
    return "mr" if sum(weights.get(group, 0) for group in letter_groups(question)) > 0 else "hi"


def devanagari_words(text: str) -> list[str]:
    # a letter with a dot, such as ड़, can be stored in two ways
    text = unicodedata.normalize("NFC", JOINERS.sub("", text))
    return re.findall(r"[\u0900-\u0963]+", text)


def letter_groups(text: str) -> Iterator[str]:
    """Every run of 1 to 4 letters in the Devanagari words, with the word's ends marked."""
    for word in devanagari_words(text):
        marked = f"^{word}$"
        for size in range(1, LONGEST_GROUP + 1):
            for start in range(len(marked) - size + 1):
                yield marked[start : start + size]


@cache
def _weights() -> dict[str, float]:
    """Above zero means typical of Marathi, below zero typical of Hindi."""
    weights: dict[str, float] = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
    return weights
