"""Split parsed acts into retrieval chunks.

One article = one chunk whenever it fits; legal questions are usually answered by a
single article, and the article is the unit we cite. Long articles (definitions,
tax rates) are split on paragraph boundaries with a small overlap. Every chunk carries a
context header (act › chapter › article) so that a chunk like "2) ... " is still
retrievable by what it is about.
"""

from __future__ import annotations

from kzlaw.ingest.models import Article, Chunk, LawDocument

PREAMBLE_LABEL = {"rus": "Преамбула", "kaz": "Преамбула"}


def _windows(paragraphs: list[str], max_chars: int, overlap: int) -> list[list[str]]:
    """Greedy paragraph packing. A single oversized paragraph is hard-split."""
    pieces: list[str] = []
    for p in paragraphs:
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)

    windows: list[list[str]] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        if current and size + len(piece) + 1 > max_chars:
            windows.append(current)
            current = current[-overlap:] if overlap else []
            size = sum(len(x) + 1 for x in current)
            if size + len(piece) + 1 > max_chars:  # overlap alone would overflow
                current, size = [], 0
        current.append(piece)
        size += len(piece) + 1
    if current:
        windows.append(current)
    return windows


def _context_header(doc: LawDocument, article: Article) -> str:
    return " › ".join([doc.title, *article.hierarchy.path(), article.heading])


def chunk_article(
    doc: LawDocument, article: Article, max_chars: int = 2000, overlap: int = 1
) -> list[Chunk]:
    if not article.paragraphs:
        return []
    header = _context_header(doc, article)
    windows = _windows(article.paragraphs, max_chars, overlap)
    url = doc.url(article.anchor)
    return [
        Chunk(
            id=f"{doc.ngr}:{doc.language}:{article.number}:{i}",
            ngr=doc.ngr,
            language=doc.language,
            law_title=doc.title,
            article_number=article.number,
            article_title=article.title,
            hierarchy=article.hierarchy.path(),
            chunk_index=i,
            chunk_count=len(windows),
            url=url,
            text="\n".join(window),
            context_header=header,
        )
        for i, window in enumerate(windows)
    ]


def chunk_document(
    doc: LawDocument,
    max_chars: int = 2000,
    overlap: int = 1,
    include_preamble: bool = False,
    include_repealed: bool = False,
) -> list[Chunk]:
    articles = [a for a in doc.articles if include_repealed or not a.repealed]
    if include_preamble and doc.preamble:
        label = PREAMBLE_LABEL[doc.language]
        articles.insert(0, Article(number=label, heading=label, paragraphs=doc.preamble))
    chunks: list[Chunk] = []
    for article in articles:
        chunks.extend(chunk_article(doc, article, max_chars, overlap))
    return chunks
