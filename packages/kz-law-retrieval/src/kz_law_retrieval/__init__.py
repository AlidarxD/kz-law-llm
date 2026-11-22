"""Retrieval over the legislation of Kazakhstan (Russian and Kazakh).

BM25 + multilingual-e5 (ONNX) hybrid search fused with reciprocal rank fusion, reranked by a
multilingual cross-encoder. Public API: `Retriever.search` and `Retriever.get_article`.
"""

from kz_law_retrieval.corpus import ArticleStore, load_chunks, merge_chunk_texts
from kz_law_retrieval.factory import METHODS, RetrieverConfig, build_searcher, collection_name
from kz_law_retrieval.retriever import Retriever
from kz_law_retrieval.text import detect_language
from kz_law_retrieval.types import (
    Article,
    Chunk,
    CodeInfo,
    Hit,
    Language,
    Searcher,
    normalize_language,
)

__version__ = "0.1.0"

__all__ = [
    "METHODS",
    "Article",
    "ArticleStore",
    "Chunk",
    "CodeInfo",
    "Hit",
    "Language",
    "Retriever",
    "RetrieverConfig",
    "Searcher",
    "build_searcher",
    "collection_name",
    "detect_language",
    "load_chunks",
    "merge_chunk_texts",
    "normalize_language",
]
