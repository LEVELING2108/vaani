from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

Language = Literal["en", "hi", "mr"]


class Release(BaseModel):
    """One press release in one language, ready for chunking."""

    model_config = ConfigDict(frozen=True)

    release_id: int
    language: Language
    title: str
    subtitle: str | None
    ministry: str | None
    published_at: datetime
    text: str
    # the same release in our other languages, as language -> release id
    translations: dict[Language, int]
    source_url: str
    attribution: str = "Press Information Bureau, Government of India"
