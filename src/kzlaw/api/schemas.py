"""Request and response models of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ApiLanguage = Literal["ru", "kk"]

DISCLAIMER = {
    "ru": "Не является юридической консультацией. Проверяйте статью по ссылке на adilet.zan.kz.",
    "kk": "Заң кеңесі емес. Бапты adilet.zan.kz сілтемесі бойынша тексеріңіз.",
}


class ArticleRef(BaseModel):
    """An article given to the model or cited in an answer."""

    index: int = Field(description="Source number, as written in the answer: [n]")
    code: str = Field(description="Adilet document code, e.g. K1500000414")
    number: str
    law_title: str
    heading: str
    url: str


class SearchResult(BaseModel):
    code: str
    number: str
    law_title: str
    heading: str
    url: str
    score: float | None
    snippet: str


class SearchResponse(BaseModel):
    query: str
    language: ApiLanguage
    method: str
    results: list[SearchResult]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Сколько дней отпуска положено работнику?"])
    language: ApiLanguage | None = Field(None, description="Detected from the question if unset")
    code: str | None = Field(None, description="Search one act only, e.g. K1500000414")


class AskResponse(BaseModel):
    question: str
    language: ApiLanguage
    answer: str
    refused: bool = Field(description="The indexed law does not answer the question")
    citations: list[ArticleRef] = Field(description="Sources cited in the answer, in order")
    sources: list[ArticleRef] = Field(description="All articles given to the model")
    invalid_citations: list[int] = Field(description="[n] markers that match no source")
    truncated: bool
    model: str | None
    latency_ms: int
    disclaimer: str


class ArticleResponse(BaseModel):
    code: str
    number: str
    language: ApiLanguage
    law_title: str
    heading: str
    hierarchy: list[str]
    url: str
    text: str


class CodeResponse(BaseModel):
    code: str
    language: ApiLanguage
    title: str
    articles: int


class IngestJobRequest(BaseModel):
    force: bool = Field(False, description="Re-download acts that are already cached")


class IndexJobRequest(BaseModel):
    model: str | None = Field(None, description="Embedding model key, e.g. e5-base-int8")
    force: bool = Field(False, description="Recompute cached embeddings")


class JobResponse(BaseModel):
    id: str
    state: str = Field(description="PENDING | STARTED | PROGRESS | SUCCESS | FAILURE | RETRY")
    step: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
