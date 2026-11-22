from __future__ import annotations

from kz_law_retrieval import Chunk
from pydantic import BaseModel, Field

from kzlaw.corpus import Language

__all__ = ["Article", "Chunk", "Hierarchy", "LawDocument"]


class Hierarchy(BaseModel):
    """Position of an article inside the act: Part > Section > Chapter > Paragraph."""

    part: str | None = None
    section: str | None = None
    chapter: str | None = None
    paragraph: str | None = None

    def path(self) -> list[str]:
        return [x for x in (self.part, self.section, self.chapter, self.paragraph) if x]


class Article(BaseModel):
    number: str = Field(description='Article number as written: "1", "18-1", "Преамбула"')
    title: str = ""
    heading: str = Field(description='Full heading line, e.g. "Статья 1. Основные понятия"')
    anchor: str | None = Field(None, description="HTML anchor on adilet, e.g. z1")
    hierarchy: Hierarchy = Field(default_factory=Hierarchy)
    paragraphs: list[str] = Field(default_factory=list)
    amendments: list[str] = Field(
        default_factory=list, description='Footnotes ("Сноска. ...") about amendments'
    )
    repealed: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


class LawDocument(BaseModel):
    ngr: str
    language: Language
    title: str
    official_name: str = ""
    status: str = ""
    adoption_date: str | None = None
    updated_at: str | None = None
    preamble: list[str] = Field(default_factory=list)
    articles: list[Article] = Field(default_factory=list)

    def url(self, anchor: str | None = None) -> str:
        base = f"https://adilet.zan.kz/{self.language}/docs/{self.ngr}"
        return f"{base}#{anchor}" if anchor else base
