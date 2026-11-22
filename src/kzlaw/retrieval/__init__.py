"""Retrieval is provided by the `kz_law_retrieval` package (packages/kz-law-retrieval).

This module only maps the app's settings onto the package configuration, so the CLI,
evaluation and generation share one code path."""

from __future__ import annotations

from kz_law_retrieval import RetrieverConfig, Searcher
from kz_law_retrieval import build_searcher as _build_searcher

from kzlaw.config import Settings


def retriever_config(
    settings: Settings, model_key: str | None = None, method: str = "hybrid+rerank"
) -> RetrieverConfig:
    return RetrieverConfig(
        data_dir=settings.data_dir,
        method=method,
        embedding_model=model_key or settings.embedding_model,
        qdrant_url=settings.qdrant_url,
        models_cache_dir=settings.models_cache_dir,
        onnx_threads=settings.onnx_threads,
        retrieval_candidates=settings.retrieval_candidates,
        rerank_candidates=settings.rerank_candidates,
    )


def build_searcher(method: str, settings: Settings, model_key: str | None = None) -> Searcher:
    return _build_searcher(method, retriever_config(settings, model_key, method))
