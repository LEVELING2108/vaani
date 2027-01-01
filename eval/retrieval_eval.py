"""Score the search on the evaluation questions: python -m eval.retrieval_eval"""

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.retrieval.embedder import BgeM3Embedder, Embedder, Vector
from backend.rag_service.retrieval.models import Chunk, SearchResult
from backend.rag_service.retrieval.store import DEFAULT_MODE, ChunkStore, Mode
from eval.metrics import confidence_interval, hit, ndcg, reciprocal_rank
from eval.questions import LANGUAGES, Fact, Language, find_answers, load_facts

MODES: tuple[Mode, ...] = ("keyword", "dense", "hybrid")
DEPTH = 10

Score = Callable[["Ranking"], float]


class Searcher(Protocol):
    def search(self, question: str, *, limit: int, mode: Mode) -> list[SearchResult]: ...

    def search_with_rules(self, question: str) -> list[SearchResult]: ...


class CachedEmbedder:
    """Each question is searched several times, and embedding it is the slow part."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._vectors: dict[str, Vector] = {}

    def embed(self, text: str) -> Vector:
        if text not in self._vectors:
            self._vectors[text] = self._embedder.embed(text)
        return self._vectors[text]


@dataclass(frozen=True)
class Ranking:
    """What one search returned for one question, as right or wrong per place."""

    fact: Fact
    language: Language
    right: list[bool]
    total_right: int
    # whether a document in the language of the question holds the answer
    same_language: bool


SCORES: dict[str, Score] = {
    "hit@1": lambda ranking: hit(ranking.right, 1),
    "hit@5": lambda ranking: hit(ranking.right, 5),
    "MRR@10": lambda ranking: reciprocal_rank(ranking.right),
    "nDCG@10": lambda ranking: ndcg(ranking.right, ranking.total_right, DEPTH),
}


def rank_all(
    store: Searcher, facts: Sequence[Fact], chunks: Sequence[Chunk]
) -> tuple[dict[Mode, list[Ranking]], list[Ranking]]:
    """Rankings per search mode, and the passages the answer is actually written from."""
    answers = find_answers(facts, chunks)
    languages = {chunk.id: chunk.language for chunk in chunks}
    searched: dict[Mode, list[Ranking]] = {mode: [] for mode in MODES}
    given: list[Ranking] = []

    for fact in facts:
        wanted = answers[fact.id]
        if not wanted:
            continue
        for language in LANGUAGES:
            question = fact.wording(language).question
            same_language = any(languages[chunk_id] == language for chunk_id in wanted)

            def judge(
                results: Iterable[SearchResult],
                fact: Fact = fact,
                language: Language = language,
                wanted: set[str] = wanted,
                same_language: bool = same_language,
            ) -> Ranking:
                right = [result.chunk.id in wanted for result in results]
                return Ranking(fact, language, right, len(wanted), same_language)

            for mode in MODES:
                searched[mode].append(judge(store.search(question, limit=DEPTH, mode=mode)))
            given.append(judge(store.search_with_rules(question)))
    return searched, given


def per_fact(rankings: Iterable[Ranking], score: Score) -> list[float]:
    """One value per fact. Its three wordings are not independent questions."""
    values: dict[str, list[float]] = defaultdict(list)
    for ranking in rankings:
        values[ranking.fact.id].append(score(ranking))
    return [sum(row) / len(row) for row in values.values()]


def report(searched: dict[Mode, list[Ranking]], given: list[Ranking]) -> str:
    baseline = searched[DEFAULT_MODE]
    facts = len({ranking.fact.id for ranking in baseline})
    lines = [f"{len(baseline)} questions on {facts} facts, mean [95% interval]", ""]

    lines.append("| Search | " + " | ".join(SCORES) + " |")
    lines.append("| --- |" + " --- |" * len(SCORES))
    for mode, rankings in searched.items():
        cells = []
        for score in SCORES.values():
            interval = confidence_interval(per_fact(rankings, score))
            cells.append(f"{interval.mean:.2f} [{interval.low:.2f}, {interval.high:.2f}]")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")

    lines += ["", f"Difference from {DEFAULT_MODE} on the same questions:", ""]
    lines.append("| Search | " + " | ".join(SCORES) + " |")
    lines.append("| --- |" + " --- |" * len(SCORES))
    for mode, rankings in searched.items():
        if mode == DEFAULT_MODE:
            continue
        cells = []
        for score in SCORES.values():
            pairs = zip(per_fact(rankings, score), per_fact(baseline, score), strict=True)
            interval = confidence_interval([other - ours for other, ours in pairs])
            cells.append(f"{interval.mean:+.2f} [{interval.low:+.2f}, {interval.high:+.2f}]")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")

    reached = confidence_interval(per_fact(given, lambda ranking: float(any(ranking.right))))
    lines += [
        "",
        "Questions where a right passage reaches the language model, with the eligibility rules "
        f"added: {reached.mean:.2f} [{reached.low:.2f}, {reached.high:.2f}]",
        "",
        f"| {DEFAULT_MODE}, by group | questions | " + " | ".join(SCORES) + " |",
        "| --- | --- |" + " --- |" * len(SCORES),
    ]
    groups: dict[str, list[Ranking]] = defaultdict(list)
    for language in LANGUAGES:
        groups[f"asked in {language}"] = [r for r in baseline if r.language == language]
    groups["answer in the same language"] = [r for r in baseline if r.same_language]
    groups["answer only in another language"] = [r for r in baseline if not r.same_language]
    for ranking in baseline:
        groups[f"type: {ranking.fact.type}"].append(ranking)
    for ranking in baseline:
        groups[f"scheme: {ranking.fact.scheme}"].append(ranking)
    for name, rankings in groups.items():
        if rankings:
            means = [sum(map(score, rankings)) / len(rankings) for score in SCORES.values()]
            cells = [f"{mean:.2f}" for mean in means]
            lines.append(f"| {name} | {len(rankings)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def misses(rankings: Iterable[Ranking]) -> list[str]:
    return [
        f"{ranking.fact.id} ({ranking.language}): {ranking.fact.wording(ranking.language).question}"
        for ranking in rankings
        if not any(ranking.right)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.retrieval_eval", description=__doc__)
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="choose settings on dev, and use test only for the final numbers",
    )
    parser.add_argument("--misses", action="store_true", help="list the questions that failed")
    args = parser.parse_args()

    facts = [fact for fact in load_facts() if args.split in (fact.split, "all")]
    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    store = ChunkStore(client, CachedEmbedder(BgeM3Embedder()))
    searched, given = rank_all(store, facts, store.all_chunks())
    print(report(searched, given))
    if args.misses:
        print("\nNo right passage reaches the language model:")
        print("\n".join(misses(given)))


if __name__ == "__main__":
    main()
