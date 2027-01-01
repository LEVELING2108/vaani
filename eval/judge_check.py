"""Try the judge on answers with a known verdict: python -m eval.judge_check"""

import asyncio
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient

from backend.rag_service.config import Settings
from backend.rag_service.generation.prompts import numbered_passage
from backend.rag_service.retrieval.embedder import BgeM3Embedder
from backend.rag_service.retrieval.store import ChunkStore
from eval.judge import Verdict, judge
from eval.questions import Language, find_answers, load_facts
from eval.saved import DAY, REPLIES, judge_model

CASES = Path("eval/dataset/judge_cases.toml")


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact: str
    language: Language
    answer: str
    verdict: Verdict
    supported: bool | None = None


def load_cases(path: Path = CASES) -> list[Case]:
    with path.open("rb") as file:
        return [Case.model_validate(row) for row in tomllib.load(file)["case"]]


async def main() -> None:
    settings = Settings()
    store = ChunkStore(QdrantClient(url=settings.qdrant_url), BgeM3Embedder())
    chunks = store.all_chunks()
    facts = {fact.id: fact for fact in load_facts()}
    evidence = find_answers(list(facts.values()), chunks)
    model = judge_model(settings, REPLIES, longest_wait=DAY)

    agreed = 0
    cases = load_cases()
    for case in cases:
        wording = facts[case.fact].wording(case.language)
        passages = [
            numbered_passage(1, chunk) for chunk in chunks if chunk.id in evidence[case.fact]
        ][:1]
        result = await judge(model, wording.question, wording.answer, case.answer, passages)
        same = result.verdict == case.verdict and case.supported in (None, result.supported)
        agreed += same
        print(
            f"{'ok  ' if same else 'DIFF'} {case.fact} ({case.language}): "
            f"{result.verdict}, supported {result.supported}. {result.reason}",
            flush=True,
        )
    print(f"\nThe judge agrees on {agreed} of {len(cases)} cases.")


if __name__ == "__main__":
    asyncio.run(main())
