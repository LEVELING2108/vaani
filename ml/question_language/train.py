"""Learn to tell Hindi questions from Marathi ones: python -m ml.question_language.train

Learns from half of the questions on Tatoeba and half of the scheme documents, and is scored
on the other halves. Questions alone are everyday language, without the formal words of schemes.
"""

import argparse
import bz2
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import httpx

from backend.rag_service.generation.language import (
    WEIGHTS_FILE,
    letter_groups,
    question_language,
)
from ingestion.index.documents import load_documents

SPOKEN = ("hi", "mr")
TATOEBA_CODES = {"hi": "hin", "mr": "mar"}
TATOEBA_URL = "https://downloads.tatoeba.org/exports/per_language/{code}/{code}_sentences.tsv.bz2"
# groups seen less often than this are left out, which keeps the file small
MIN_COUNT = 5
# stands for a count of zero, so a group seen in only one language does not decide alone
SMOOTHING = 0.5
TRAINING_PIECE_WORDS = 8
TEST_PIECE_WORDS = 3

Half = Literal[0, 1]


def learn(texts: Mapping[str, Iterable[str]]) -> dict[str, float]:
    """Log of how much more often each letter group occurs in Marathi than in Hindi."""
    counts = {
        language: Counter(group for text in texts[language] for group in letter_groups(text))
        for language in SPOKEN
    }
    kept = sorted(
        group for group, count in (counts["hi"] + counts["mr"]).items() if count >= MIN_COUNT
    )
    totals = {
        language: sum(counts[language][group] + SMOOTHING for group in kept) for language in SPOKEN
    }

    def share(group: str, language: str) -> float:
        return (counts[language][group] + SMOOTHING) / totals[language]

    return {group: round(math.log(share(group, "mr") / share(group, "hi")), 2) for group in kept}


def tatoeba_questions(path: Path, half: Half) -> list[str]:
    """Questions in a fixed random order. The same sentence is always in the same half."""
    lines = bz2.decompress(path.read_bytes()).decode("utf-8").splitlines()
    sentences = {line.split("\t")[2].strip() for line in lines}
    numbered = {
        int(hashlib.md5(text.encode(), usedforsecurity=False).hexdigest(), 16): text
        for text in sentences
        if text.endswith("?") and any(letter_groups(text))
    }
    return [text for number, text in sorted(numbered.items()) if number % 2 == half]


def pieces(text: str, size: int) -> list[str]:
    """Runs of Devanagari words, as long as a question or a typed search."""
    words = text.split()
    runs = [words[start : start + size] for start in range(0, len(words) - size + 1, size)]
    return [
        " ".join(run) for run in runs if all(re.search(r"[\u0900-\u0963]{2}", word) for word in run)
    ]


def document_texts(manifest: Path, processed: Path, half: Half) -> dict[str, list[str]]:
    documents = load_documents(manifest, processed)
    texts: dict[str, list[str]] = {}
    for language in SPOKEN:
        same = [document for document in documents if document.language == language]
        texts[language] = [
            " ".join(page.text for page in document.pages) for document in same[half::2]
        ]
    return texts


def wrong_share(texts: Sequence[str], language: str) -> float:
    return sum(question_language(text) != language for text in texts) / len(texts)


def download(language: str, folder: Path) -> Path:
    path = folder / f"{TATOEBA_CODES[language]}.tsv.bz2"
    if not path.exists():
        url = TATOEBA_URL.format(code=TATOEBA_CODES[language])
        response = httpx.get(url, timeout=60, follow_redirects=True).raise_for_status()
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.question_language.train")
    parser.add_argument("--manifest", type=Path, default=Path("ingestion/documents.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    files = {language: download(language, args.data_dir / "tatoeba") for language in SPOKEN}

    questions = {language: tatoeba_questions(files[language], 0) for language in SPOKEN}
    # Tatoeba has far more Marathi; with equal numbers neither language is favoured
    equal = min(map(len, questions.values()))
    documents = document_texts(args.manifest, args.data_dir / "processed", 0)
    weights = learn(
        {
            language: questions[language][:equal]
            + [
                piece
                for text in documents[language]
                for piece in pieces(text, TRAINING_PIECE_WORDS)
            ]
            for language in SPOKEN
        }
    )
    WEIGHTS_FILE.write_text(
        json.dumps(weights, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(weights)} letter groups saved to {WEIGHTS_FILE.name}")

    unseen = document_texts(args.manifest, args.data_dir / "processed", 1)
    for language in SPOKEN:
        asked = tatoeba_questions(files[language], 1)
        short = [piece for text in unseen[language] for piece in pieces(text, TEST_PIECE_WORDS)]
        print(
            f"{language}: {wrong_share(asked, language):.2%} of {len(asked)} questions wrong, "
            f"{wrong_share(short, language):.1%} of {len(short)} short pieces of documents wrong"
        )


if __name__ == "__main__":
    main()
