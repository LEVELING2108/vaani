from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Chunk(BaseModel):
    """A passage of a document, with everything needed to cite it."""

    model_config = ConfigDict(frozen=True)

    id: str
    document_id: str
    title: str
    scheme: str
    language: Literal["en", "hi", "mr"]
    source_url: str
    # rules change, so an answer needs to know how old its source is
    published: date
    first_page: int
    last_page: int
    text: str
    # from a document that holds the official eligibility rules of its scheme
    eligibility_rules: bool = False
    # what the document says elsewhere and the passage needs to be understood
    note: str | None = None
    # numbers on these pages that could not be checked against the PDF
    numbers_to_review: int = 0

    @property
    def search_text(self) -> str:
        """The passage with its title, since a passage alone may not name its scheme."""
        return f"{self.title}\n{self.text}"


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
