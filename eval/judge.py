"""Asks a second language model whether an answer is right and backed by its sources."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from backend.rag_service.generation.llm_client import LanguageModel

Verdict = Literal["right", "partly", "wrong", "declined"]

INSTRUCTIONS = """\
You check answers that an assistant gave about Indian government schemes. The assistant may \
only use the passages it was given. Judge only from the texts below, never from what you know \
about the schemes. The texts can be in English, Hindi or Marathi, and that does not matter.

First compare the answer with the reference, which is known to be right:
- "right": it gives the person the same information as the reference on what was asked. Other \
words, more detail and advice to check other conditions are fine. So is leaving out a part of \
the reference that the question does not ask about.
- "partly": it is right as far as it goes, but misses a part of what was asked that could change \
what the person does.
- "wrong": it contradicts the reference, or a number, date or yes/no differs.
- "declined": it says that the documents do not cover the question, and gives no answer to it. \
Use this even when the passages do cover it.

If the reference is "NONE", the documents do not hold the answer. Then "declined" is the good \
verdict, also when the answer adds related facts. Use "wrong" if it claims to answer the question.

An extra claim about something that was not asked does not change the verdict, also when it \
is not in the passages.

Then go through the answer one sentence at a time and look up each claim in the passages. List \
in "unbacked" every claim that they do not say, in the words of the answer. Small ones count \
too: a number, a condition, "only" where the passages say more, or a link \
between two facts that the passages do not make. A claim is backed when the passages say the \
same in other words or in another language. Advice to check other conditions, and saying that \
something is not covered, need no backing. Use [] if every claim is backed.

Reply with JSON only:
{"reason": "one or two sentences", "unbacked": ["claim", ...], \
"verdict": "right|partly|wrong|declined"}"""


class Judgement(BaseModel):
    reason: str
    unbacked: list[str]
    verdict: Verdict

    @property
    def supported(self) -> bool:
        return not self.unbacked


async def judge(
    model: LanguageModel, question: str, reference: str | None, answer: str, passages: Sequence[str]
) -> Judgement:
    sources = "\n\n".join(passages) or "NONE"
    content = (
        f"Passages:\n{sources}\n\nQuestion: {question}\n\n"
        f"Reference: {reference or 'NONE'}\n\nAnswer: {answer}"
    )
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": content},
    ]
    reply = "".join([piece async for piece in model.stream(messages)])
    # some models put the JSON in a code block
    return Judgement.model_validate_json(reply[reply.find("{") : reply.rfind("}") + 1])
