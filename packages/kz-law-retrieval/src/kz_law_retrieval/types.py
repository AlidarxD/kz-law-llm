"""Core data types shared by every searcher and by the public `Retriever` API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field

Language = Literal["rus", "kaz"]

_LANGUAGE_ALIASES: dict[str, Language] = {
    "rus": "rus",
    "ru": "rus",
    "kaz": "kaz",
    "kk": "kaz",
    "kz": "kaz",
}


def normalize_language(lang: str) -> Language:
    """Accept corpus codes (rus/kaz) and ISO 639-1 codes (ru/kk)."""
    try:
        return _LANGUAGE_ALIASES[lang.lower()]
    except KeyError:
        raise ValueError(f"Unsupported language {lang!r}; use ru|kk (or rus|kaz)") from None


class Chunk(BaseModel):
    """One retrieval unit: a whole article, or a paragraph window of a long one."""

    id: str
    ngr: str
    language: Language
    law_title: str
    article_number: str
    article_title: str
    hierarchy: list[str]
    chunk_index: int
    chunk_count: int
    url: str
    text: str = Field(description="Article text of this chunk, without the context header")
    context_header: str = Field(description="Law › chapter › article line prepended for embedding")

    @property
    def embedding_text(self) -> str:
        return f"{self.context_header}\n{self.text}"

    @property
    def heading(self) -> str:
        return self.context_header.split(" › ")[-1]


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def article_key(self) -> tuple[str, str]:
        return self.chunk.ngr, self.chunk.article_number


class Searcher(Protocol):
    name: str

    def search(
        self, query: str, language: Language, k: int = 10, code: str | None = None
    ) -> list[Hit]: ...


class Article(BaseModel):
    """An article of a legal act, as returned by `Retriever.search` and `get_article`."""

    code: str = Field(description="Adilet document code (ngr), e.g. K1500000414")
    number: str = Field(description='Article number as written: "88", "18-1", "Преамбула"')
    language: Language
    law_title: str
    title: str = ""
    heading: str = Field(description='Heading line, e.g. "Статья 88. Ежегодный отпуск"')
    hierarchy: list[str] = Field(default_factory=list)
    url: str
    text: str
    score: float | None = Field(None, description="Retrieval score (search results only)")

    @property
    def key(self) -> str:
        """Stable identifier: `<code>:<language>:<number>`."""
        return f"{self.code}:{self.language}:{self.number}"


class CodeInfo(BaseModel):
    """A legal act present in the index, in one language."""

    code: str
    language: Language
    title: str
    articles: int
