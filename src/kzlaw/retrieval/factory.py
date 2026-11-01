"""Build a searcher from a method name, so CLI, API and evaluation share one code path."""

from __future__ import annotations

from functools import lru_cache

from kzlaw.config import Settings
from kzlaw.retrieval.bm25 import BM25Searcher
from kzlaw.retrieval.chunks import load_chunks
from kzlaw.retrieval.types import Searcher

METHODS = ("bm25", "dense", "hybrid", "bm25+rerank", "dense+rerank", "hybrid+rerank")


def collection_name(model_key: str) -> str:
    return "chunks_" + model_key.replace(".", "_").replace("-", "_")


@lru_cache(maxsize=1)
def _bm25(chunks_dir) -> BM25Searcher:
    return BM25Searcher(load_chunks(chunks_dir))


def build_searcher(method: str, settings: Settings, model_key: str | None = None) -> Searcher:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    base_name, _, rerank = method.partition("+")
    model_key = model_key or settings.embedding_model

    def dense() -> Searcher:
        from kzlaw.retrieval.dense import DenseSearcher, make_client
        from kzlaw.retrieval.embeddings import MODELS, Embedder

        embedder = Embedder(MODELS[model_key], settings.models_cache_dir, settings.onnx_threads)
        client = make_client(settings.data_dir, settings.qdrant_url)
        return DenseSearcher(embedder, client, collection_name(model_key))

    if base_name == "bm25":
        searcher: Searcher = _bm25(settings.chunks_dir)
    elif base_name == "dense":
        searcher = dense()
    else:
        from kzlaw.retrieval.hybrid import HybridSearcher

        searcher = HybridSearcher(
            [_bm25(settings.chunks_dir), dense()], candidates=settings.retrieval_candidates
        )

    if rerank:
        from kzlaw.retrieval.hybrid import RerankingSearcher

        searcher = RerankingSearcher(
            searcher,
            candidates=settings.rerank_candidates,
            cache_dir=settings.models_cache_dir,
            threads=settings.onnx_threads,
        )
    return searcher
