"""Loading chunk files and reassembling whole articles from their chunks."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from kz_law_retrieval.types import Article, Chunk, CodeInfo, Hit, Language


def load_chunks(chunks_dir: Path, language: Language | None = None) -> list[Chunk]:
    """Read `<ngr>_<lang>.jsonl` chunk files written by the ingestion pipeline."""
    pattern = f"*_{language}.jsonl" if language else "*.jsonl"
    chunks: list[Chunk] = []
    for path in sorted(Path(chunks_dir).glob(pattern)):
        with path.open(encoding="utf-8") as f:
            chunks.extend(Chunk.model_validate_json(line) for line in f if line.strip())
    if not chunks:
        raise FileNotFoundError(f"No chunks in {chunks_dir}. Run the ingestion pipeline first.")
    return chunks


def merge_chunk_texts(chunks: list[Chunk]) -> str:
    """Join chunks of one article in order, dropping the paragraph overlap between
    consecutive windows (the chunker repeats the last paragraph(s) of a window)."""
    paragraphs: list[str] = []
    prev_index: int | None = None
    for chunk in sorted(chunks, key=lambda c: c.chunk_index):
        current = chunk.text.split("\n")
        if prev_index is not None and chunk.chunk_index == prev_index + 1:
            overlap = 0
            for j in range(min(len(current), len(paragraphs)), 0, -1):
                if paragraphs[-j:] == current[:j]:
                    overlap = j
                    break
            current = current[overlap:]
        paragraphs.extend(current)
        prev_index = chunk.chunk_index
    return "\n".join(paragraphs)


def article_from_chunks(chunks: list[Chunk], score: float | None = None) -> Article:
    first = min(chunks, key=lambda c: c.chunk_index)
    return Article(
        code=first.ngr,
        number=first.article_number,
        language=first.language,
        law_title=first.law_title,
        title=first.article_title,
        heading=first.heading,
        hierarchy=first.hierarchy,
        url=first.url,
        text=merge_chunk_texts(chunks),
        score=score,
    )


def group_hits(hits: list[Hit], max_articles: int) -> list[Article]:
    """Collapse ranked chunk hits into ranked articles (best chunk decides the rank)."""
    grouped: dict[tuple[str, str], list[Hit]] = {}
    for hit in hits:
        key = hit.article_key
        if key not in grouped and len(grouped) >= max_articles:
            continue
        grouped.setdefault(key, []).append(hit)
    return [
        article_from_chunks([h.chunk for h in group], score=group[0].score)
        for group in grouped.values()
    ]


class ArticleStore:
    """In-memory lookup of every indexed article by (code, language, number)."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks: dict[tuple[str, Language, str], list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            self._chunks[(chunk.ngr, chunk.language, chunk.article_number)].append(chunk)

    def get(self, code: str, number: str, language: Language) -> Article | None:
        chunks = self._chunks.get((code, language, str(number)))
        return article_from_chunks(chunks) if chunks else None

    def codes(self) -> list[CodeInfo]:
        counts: dict[tuple[str, Language], int] = defaultdict(int)
        titles: dict[tuple[str, Language], str] = {}
        for code, lang, _ in self._chunks:
            counts[(code, lang)] += 1
        for (code, lang, _), chunks in self._chunks.items():
            titles.setdefault((code, lang), chunks[0].law_title)
        return [
            CodeInfo(code=code, language=lang, title=titles[(code, lang)], articles=n)
            for (code, lang), n in sorted(counts.items())
        ]

    def articles(self, code: str, language: Language) -> list[Article]:
        """All articles of one act in corpus order, with full text."""
        return [
            article_from_chunks(chunks)
            for (c, lang, _), chunks in self._chunks.items()
            if c == code and lang == language
        ]
