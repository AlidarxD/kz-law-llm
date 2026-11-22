"""Build a searcher from a method name, so every caller shares one code path."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from kz_law_retrieval.bm25 import BM25Searcher
from kz_law_retrieval.corpus import load_chunks
from kz_law_retrieval.types import Searcher

METHODS = ("bm25", "dense", "hybrid", "bm25+rerank", "dense+rerank", "hybrid+rerank")


@dataclass(frozen=True)
class RetrieverConfig:
    """Where the index lives and how to search it.

    `data_dir` is the directory produced by the kz-law-llm ingestion and indexing steps:
    `chunks/*.jsonl` (required) and, for dense methods, `qdrant/` (embedded Qdrant storage)
    unless `qdrant_url` points at a Qdrant server.
    """

    data_dir: Path = Path("data")
    method: str = "hybrid+rerank"
    embedding_model: str = "e5-base-int8"
    qdrant_url: str | None = None
    models_cache_dir: Path | None = None
    onnx_threads: int | None = None
    retrieval_candidates: int = 50
    rerank_candidates: int = 30
    chunk_candidates: int = 30  # chunks retrieved per query before grouping into articles

    @property
    def chunks_dir(self) -> Path:
        return Path(self.data_dir) / "chunks"


def collection_name(model_key: str) -> str:
    return "chunks_" + model_key.replace(".", "_").replace("-", "_")


@lru_cache(maxsize=1)
def _bm25(chunks_dir: Path) -> BM25Searcher:
    return BM25Searcher(load_chunks(chunks_dir))


def build_searcher(method: str, config: RetrieverConfig) -> Searcher:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    base_name, _, rerank = method.partition("+")

    def dense() -> Searcher:
        from kz_law_retrieval.dense import DenseSearcher, make_client
        from kz_law_retrieval.embeddings import MODELS, Embedder

        embedder = Embedder(
            MODELS[config.embedding_model], config.models_cache_dir, config.onnx_threads
        )
        client = make_client(Path(config.data_dir), config.qdrant_url)
        return DenseSearcher(embedder, client, collection_name(config.embedding_model))

    if base_name == "bm25":
        searcher: Searcher = _bm25(config.chunks_dir)
    elif base_name == "dense":
        searcher = dense()
    else:
        from kz_law_retrieval.hybrid import HybridSearcher

        searcher = HybridSearcher(
            [_bm25(config.chunks_dir), dense()], candidates=config.retrieval_candidates
        )

    if rerank:
        from kz_law_retrieval.hybrid import RerankingSearcher

        searcher = RerankingSearcher(
            searcher,
            candidates=config.rerank_candidates,
            cache_dir=config.models_cache_dir,
            threads=config.onnx_threads,
        )
    return searcher
