"""Try the judge on answers with a known verdict: python -m eval.judge_check"""

import asyncio
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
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

    kind: Literal["addition", "detail", "basic"]
    fresh: bool = False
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

    verdicts: dict[str, list[bool]] = defaultdict(list)
    backing: dict[str, list[bool]] = defaultdict(list)
    for case in load_cases():
        wording = facts[case.fact].wording(case.language)
        passages = [
            numbered_passage(1, chunk) for chunk in chunks if chunk.id in evidence[case.fact]
        ][:1]
        group = f"{case.kind}, fresh" if case.fresh else case.kind
        try:
            result = await judge(model, wording.question, wording.answer, case.answer, passages)
        except ValidationError:
            verdicts[group].append(False)
            backing[group].append(False)
            print(f"DIFF {case.fact} ({case.language}): the reply could not be read", flush=True)
            continue
        verdicts[group].append(result.verdict == case.verdict)
        if case.supported is not None:
            backing[group].append(result.supported == case.supported)
        same = result.verdict == case.verdict and case.supported in (None, result.supported)
        print(
            f"{'ok  ' if same else 'DIFF'} {case.fact} ({case.language}): "
            f"{result.verdict}, unbacked {result.unbacked}. {result.reason}",
            flush=True,
        )
    print("\n| Cases | Verdict is right | Right about unbacked claims |\n| --- | --- | --- |")
    for name, right in verdicts.items():
        noticed = backing[name]
        print(f"| {name} | {sum(right)} of {len(right)} | {sum(noticed)} of {len(noticed)} |")


if __name__ == "__main__":
    asyncio.run(main())
