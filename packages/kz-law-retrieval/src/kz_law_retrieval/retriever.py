"""Public facade: search articles and fetch them by number."""

from __future__ import annotations

from collections.abc import Callable

from kz_law_retrieval.corpus import ArticleStore, group_hits, load_chunks
from kz_law_retrieval.factory import RetrieverConfig, build_searcher
from kz_law_retrieval.types import Article, Chunk, CodeInfo, Hit, Searcher, normalize_language


class Retriever:
    """Hybrid legal-article retrieval over the kz-law-llm index.

    >>> retriever = Retriever.from_config(RetrieverConfig(data_dir=Path("data")))
    >>> retriever.search("Сколько дней отпуска?", "ru", top_k=5)
    >>> retriever.get_article("K1500000414", "88", "ru")

    The searcher (embedding model, reranker, Qdrant client) is built on the first search, so
    `get_article` and `codes` work without loading any model.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        searcher: Searcher | Callable[[], Searcher],
        chunk_candidates: int = 30,
    ) -> None:
        self._store = ArticleStore(chunks)
        self._searcher = searcher
        self.chunk_candidates = chunk_candidates

    @classmethod
    def from_config(cls, config: RetrieverConfig) -> Retriever:
        return cls(
            load_chunks(config.chunks_dir),
            lambda: build_searcher(config.method, config),
            chunk_candidates=config.chunk_candidates,
        )

    @property
    def searcher(self) -> Searcher:
        if callable(self._searcher) and not hasattr(self._searcher, "search"):
            self._searcher = self._searcher()
        return self._searcher  # type: ignore[return-value]

    def search_hits(
        self, query: str, lang: str, code: str | None = None, k: int | None = None
    ) -> list[Hit]:
        """Ranked chunks (several may belong to one article)."""
        return self.searcher.search(
            query, normalize_language(lang), k or self.chunk_candidates, code
        )

    def search(
        self, query: str, lang: str, code: str | None = None, top_k: int = 5
    ) -> list[Article]:
        """Ranked articles; chunks of one article are merged, best chunk decides the rank."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not query.strip():
            return []
        hits = self.search_hits(query, lang, code, max(self.chunk_candidates, top_k))
        return group_hits(hits, max_articles=top_k)

    def get_article(self, code: str, number: str, lang: str) -> Article | None:
        """Full text of one article, or None if it is not in the index."""
        return self._store.get(code, str(number), normalize_language(lang))

    def codes(self) -> list[CodeInfo]:
        """Acts in the index, per language."""
        return self._store.codes()

    def articles(self, code: str, lang: str) -> list[Article]:
        """All articles of one act, in corpus order."""
        return self._store.articles(code, normalize_language(lang))
