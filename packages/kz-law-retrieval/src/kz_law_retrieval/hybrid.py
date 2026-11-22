"""Hybrid retrieval (reciprocal rank fusion) and cross-encoder reranking."""

from __future__ import annotations

from pathlib import Path

from kz_law_retrieval.types import Language
from kz_law_retrieval.types import Hit, Searcher

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3-int8"


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    """score(d) = sum over rankings of 1 / (k + rank). Robust to incomparable score scales."""
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + 1.0 / (k + rank)
            best.setdefault(hit.chunk.id, hit)
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    return [Hit(best[cid].chunk, scores[cid]) for cid in ordered]


class HybridSearcher:
    def __init__(self, searchers: list[Searcher], candidates: int = 50, rrf_k: int = 60) -> None:
        self.searchers = searchers
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.name = "hybrid(" + "+".join(s.name for s in searchers) + ")"

    def search(
        self, query: str, language: Language, k: int = 10, code: str | None = None
    ) -> list[Hit]:
        rankings = [s.search(query, language, self.candidates, code) for s in self.searchers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]


class RerankingSearcher:
    """Re-scores the top candidates of another searcher with a multilingual cross-encoder."""

    def __init__(
        self,
        base: Searcher,
        model: str = RERANKER_MODEL,
        candidates: int = 30,
        cache_dir: Path | None = None,
        threads: int | None = None,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.base = base
        self.candidates = candidates
        self._encoder = TextCrossEncoder(
            model, cache_dir=str(cache_dir) if cache_dir else None, threads=threads
        )
        self.name = f"{base.name}+rerank"

    def search(
        self, query: str, language: Language, k: int = 10, code: str | None = None
    ) -> list[Hit]:
        hits = self.base.search(query, language, self.candidates, code)
        if not hits:
            return []
        scores = list(
            self._encoder.rerank(query, [h.chunk.embedding_text for h in hits], batch_size=8)
        )
        reranked = sorted(zip(hits, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [Hit(h.chunk, float(s)) for h, s in reranked[:k]]
