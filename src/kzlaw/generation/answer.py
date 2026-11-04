"""Grounded answering: retrieved chunks -> numbered article sources -> LLM -> checked citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from kzlaw.corpus import Language
from kzlaw.generation.prompts import REFUSAL, USER_TEMPLATE, system_prompt
from kzlaw.llm.base import LLMProvider, LLMResponse
from kzlaw.retrieval.types import Hit

CITATION_RE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class Source:
    """One article given to the model; several chunks of the same article are merged."""

    index: int
    ngr: str
    article_number: str
    law_title: str
    heading: str
    url: str
    text: str

    @property
    def key(self) -> tuple[str, str]:
        return self.ngr, self.article_number

    def render(self) -> str:
        return f"[{self.index}] {self.law_title} — {self.heading}\n{self.url}\n{self.text}"


@dataclass
class Answer:
    question: str
    language: Language
    text: str
    sources: list[Source]
    cited: list[int] = field(default_factory=list)  # valid source indices, in order of use
    invalid_citations: list[int] = field(default_factory=list)
    refused: bool = False
    truncated: bool = False  # hit the output-token limit
    llm: LLMResponse | None = None

    @property
    def cited_sources(self) -> list[Source]:
        by_index = {s.index: s for s in self.sources}
        return [by_index[i] for i in self.cited]


def build_sources(hits: list[Hit], max_articles: int = 5, max_chars: int = 6000) -> list[Source]:
    """Group hits by article in rank order; keep chunk order inside an article."""
    grouped: dict[tuple[str, str], list[Hit]] = {}
    for hit in hits:
        key = hit.article_key
        if key not in grouped and len(grouped) >= max_articles:
            continue
        grouped.setdefault(key, []).append(hit)

    sources = []
    for i, group in enumerate(grouped.values(), start=1):
        group.sort(key=lambda h: h.chunk.chunk_index)
        first = group[0].chunk
        text = "\n".join(h.chunk.text for h in group)[:max_chars]
        sources.append(
            Source(
                index=i,
                ngr=first.ngr,
                article_number=first.article_number,
                law_title=first.law_title,
                heading=first.context_header.split(" › ")[-1],
                url=first.url,
                text=text,
            )
        )
    return sources


def parse_citations(text: str, indices: set[int]) -> tuple[list[int], list[int]]:
    """Split [n] markers into citations of given sources and references to nothing."""
    valid, invalid = [], []
    for m in CITATION_RE.finditer(text):
        n = int(m.group(1))
        bucket = valid if n in indices else invalid
        if n not in bucket:
            bucket.append(n)
    return valid, invalid


def is_refusal(text: str, language: Language) -> bool:
    """The prompt asks the model to *start* with the refusal sentence when the sources do not
    answer the question; related norms may follow it, so citations do not cancel a refusal."""
    head = " ".join(text.split()).lower().lstrip("*_> ")
    return head.startswith(REFUSAL[language].rstrip(".").lower())


def generate_answer(
    question: str,
    language: Language,
    sources: list[Source],
    llm: LLMProvider,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> Answer:
    if not sources:
        return Answer(question, language, REFUSAL[language], sources, refused=True)
    prompt = USER_TEMPLATE.format(
        sources="\n\n".join(s.render() for s in sources), question=question
    )
    resp = llm.generate(prompt, system_prompt(language), temperature, max_tokens)
    text = resp.text.strip()
    cited, invalid = parse_citations(text, {s.index for s in sources})
    return Answer(
        question=question,
        language=language,
        text=text,
        sources=sources,
        cited=cited,
        invalid_citations=invalid,
        refused=is_refusal(text, language),
        truncated=resp.stop_reason == "max_tokens",
        llm=resp,
    )


def format_answer(answer: Answer) -> str:
    """Answer text followed by the list of cited articles with links."""
    if answer.refused or not answer.cited:
        return answer.text
    lines = [answer.text, ""]
    for s in answer.cited_sources:
        lines.append(f"[{s.index}] {s.law_title} — {s.heading}: {s.url}")
    return "\n".join(lines)
