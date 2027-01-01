"""Score the written answers: python -m eval.answer_eval

Replies are saved, so a run that stops at the daily request limit goes on where it was.
"""

import argparse
import asyncio
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from pydantic import ValidationError
from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.generation.answer import (
    AnswerService,
    DoneEvent,
    ErrorEvent,
    Searcher,
    SourcesEvent,
    TokenEvent,
)
from backend.rag_service.generation.language import devanagari_words, question_language
from backend.rag_service.generation.llm_client import (
    LanguageModel,
    ModelBusyError,
)
from backend.rag_service.generation.prompts import numbered_passage
from backend.rag_service.retrieval.embedder import BgeM3Embedder
from backend.rag_service.retrieval.models import Chunk, SearchResult
from backend.rag_service.retrieval.store import ChunkStore
from eval.judge import Judgement, judge
from eval.metrics import share_interval
from eval.questions import LANGUAGES, Fact, Language, find_answers, load_facts
from eval.saved import DAY, MINUTE, REPLIES, answer_model, judge_model


class RecordingSearcher:
    """Remembers what the last search found, which the answer does not fully show."""

    def __init__(self, store: Searcher) -> None:
        self._store = store
        self.found: list[Chunk] = []

    def search_with_rules(self, question: str) -> list[SearchResult]:
        results = self._store.search_with_rules(question)
        self.found = [result.chunk for result in results]
        return results


@dataclass(frozen=True)
class Scored:
    fact: Fact
    language: Language
    text: str
    answered: bool
    # a passage that holds the answer was among those given to the model
    reached: bool
    # a passage that holds the answer is among the cited ones
    cites_evidence: bool
    unsupported_numbers: list[str]
    judgement: Judgement

    @property
    def good(self) -> bool:
        wanted = "declined" if self.fact.type == "no_answer" else "right"
        return self.judgement.verdict == wanted

    @property
    def right_language(self) -> bool:
        return answer_language(self.text) == self.language


def answer_language(text: str) -> Language:
    """An English answer may hold a Hindi name, and the other way round."""
    english = len(re.findall(r"[A-Za-z]+", text))
    return "en" if english > len(devanagari_words(text)) else question_language(text)


def rounds(facts: Sequence[Fact], turns: int = len(LANGUAGES)) -> Iterator[tuple[Fact, Language]]:
    """Every fact once, then again in the next language, so that a part is a fair sample.

    The file is sorted by scheme, with the unanswerable questions last, so its order is not used.
    """
    numbered = sorted(enumerate(facts), key=lambda item: sha256(item[1].id.encode()).digest())
    for turn in range(turns):
        for number, fact in numbered:
            yield fact, LANGUAGES[(number + turn) % len(LANGUAGES)]


async def score(
    fact: Fact,
    language: Language,
    searcher: RecordingSearcher,
    model: LanguageModel,
    judging: LanguageModel,
    evidence: set[str],
) -> Scored:
    wording = fact.wording(language)
    text = ""
    cited: list[int] = []
    done: DoneEvent | None = None
    async for event in AnswerService(searcher, model).answer(wording.question):
        match event:
            case TokenEvent():
                text += event.text
            case SourcesEvent():
                cited = [source.number for source in event.sources]
            case DoneEvent():
                done = event
            case ErrorEvent():
                raise ModelBusyError(f"no answer: {event.code}")
    assert done is not None
    found = searcher.found
    if done.answered:
        sources = [numbered_passage(number, found[number - 1]) for number in cited]
        judgement = await judge(judging, wording.question, wording.answer, text, sources)
    else:
        judgement = Judgement(reason="gave no answer", unbacked=[], verdict="declined")
    return Scored(
        fact=fact,
        language=language,
        text=text,
        answered=done.answered,
        reached=any(chunk.id in evidence for chunk in found),
        cites_evidence=any(found[number - 1].id in evidence for number in cited),
        unsupported_numbers=done.unsupported_numbers,
        judgement=judgement,
    )


def _share(rows: Sequence[Scored], passes: Callable[[Scored], bool]) -> str:
    """Mean and interval. The wordings of one fact are averaged first, they are not independent."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        values[row.fact.id].append(float(passes(row)))
    interval = share_interval([sum(value) / len(value) for value in values.values()])
    return f"{interval.mean:.2f} [{interval.low:.2f}, {interval.high:.2f}] | {len(rows)}"


def report(rows: Sequence[Scored]) -> str:
    answerable = [row for row in rows if row.fact.type != "no_answer"]
    groups: Mapping[str, tuple[Sequence[Scored], Callable[[Scored], bool]]] = {
        "Right answer": (answerable, lambda row: row.good),
        "Right answer, when search found it": (
            [row for row in answerable if row.reached],
            lambda row: row.good,
        ),
        "Declined, when the documents do not say": (
            [row for row in rows if row.fact.type == "no_answer"],
            lambda row: row.good,
        ),
        "All claims are in the cited passages": (
            [row for row in rows if row.answered],
            lambda row: row.judgement.supported,
        ),
        "Cites a passage that holds the answer": (
            [row for row in answerable if row.judgement.verdict == "right"],
            lambda row: row.cites_evidence,
        ),
        "No number from outside the passages": (
            [row for row in rows if row.answered],
            lambda row: not row.unsupported_numbers,
        ),
        "In the language of the question": (rows, lambda row: row.right_language),
    }
    lines = ["| Share of answers | mean [95% interval] | answers |", "| --- | --- | --- |"]
    lines += [f"| {name} | {_share(*group)} |" for name, group in groups.items() if group[0]]

    lines += ["", "| Answerable questions | right | partly | wrong | declined |"]
    lines.append("| --- | --- | --- | --- | --- |")
    tables = {
        "a right passage was found": [row for row in answerable if row.reached],
        "no right passage was found": [row for row in answerable if not row.reached],
    } | {f"asked in {name}": [r for r in answerable if r.language == name] for name in LANGUAGES}
    for name, group in tables.items():
        counts = Counter(row.judgement.verdict for row in group)
        cells = [str(counts[verdict]) for verdict in ("right", "partly", "wrong", "declined")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def details(row: Scored) -> str:
    wording = row.fact.wording(row.language)
    return "\n".join(
        [
            f"## {row.fact.id} ({row.language}): {row.judgement.verdict}"
            + ("" if row.judgement.supported else ", not fully supported")
            + ("" if row.reached else ", no right passage found"),
            f"Question: {wording.question}",
            f"Reference: {wording.answer or 'the documents do not say'}",
            f"Answer: {row.text}",
            f"Judge: {row.judgement.reason}",
            *(f"Not in the passages: {claim}" for claim in row.judgement.unbacked),
            "",
        ]
    )


async def run(args: argparse.Namespace) -> list[Scored]:
    settings = Settings()
    longest_wait = DAY if args.keep_going else MINUTE
    model = answer_model(settings, args.replies, longest_wait)
    judging = judge_model(settings, args.replies, longest_wait)
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    store = ChunkStore(client, BgeM3Embedder())
    facts = [fact for fact in load_facts() if fact.split == args.split]
    evidence = find_answers(facts, store.all_chunks())

    rows: list[Scored] = []
    for fact, language in rounds(facts, args.rounds):
        try:
            rows.append(
                await score(
                    fact, language, RecordingSearcher(store), model, judging, evidence[fact.id]
                )
            )
        except ModelBusyError:
            # later questions may have saved replies, which are still worth scoring
            continue
        except ValidationError:
            print(f"Skipped {fact.id} {language}: the judge's reply could not be read.")
            continue
        print(f"{len(rows)} {fact.id} {language}: {rows[-1].judgement.verdict}", flush=True)
    wanted = args.rounds * len(facts)
    if len(rows) < wanted:
        print(f"\nScored {len(rows)} of {wanted} questions within the request limits.")
        print("Run the same command again later to go on.\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.answer_eval", description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--rounds",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="1 asks about every fact in one language, 3 in all three",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="wait for the daily limits too, which takes about half an hour per answer",
    )
    parser.add_argument("--replies", type=Path, default=REPLIES)
    args = parser.parse_args()
    # a used up limit is normal here, and is reported once at the end
    logging.getLogger("backend.rag_service.generation.answer").setLevel(logging.ERROR)

    rows = asyncio.run(run(args))
    if rows:
        path = args.replies / f"answers-{args.split}.md"
        path.write_text("\n".join(map(details, rows)), encoding="utf-8", newline="\n")
        print(report(rows))
        print(f"\nEvery answer with the judge's reason: {path}")


if __name__ == "__main__":
    main()
