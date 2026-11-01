"""Multilingual embedding models served through ONNX Runtime (fastembed).

ONNX keeps inference CPU-friendly: no PyTorch, and INT8-quantized variants where they exist.
Each model expects its own query/passage prompt format; getting it wrong silently costs
several points of recall, so the templates live next to the model names.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RETRIEVAL_TASK = (
    "Given a question about the law of Kazakhstan, retrieve the article that answers it"
)


@dataclass(frozen=True)
class EmbeddingModel:
    key: str
    hf_name: str
    query_template: str = "{text}"
    passage_template: str = "{text}"
    # Set for ONNX exports that fastembed does not ship: registered as custom models.
    onnx_file: str | None = None
    dim: int | None = None
    max_length: int = 512


E5 = {"query_template": "query: {text}", "passage_template": "passage: {text}"}

MODELS: dict[str, EmbeddingModel] = {
    m.key: m
    for m in [
        # e5-small (118M) and e5-base (278M): FP32 export vs INT8 dynamic quantization.
        EmbeddingModel(
            "e5-small", "intfloat/multilingual-e5-small", **E5, onnx_file="onnx/model.onnx", dim=384
        ),
        EmbeddingModel(
            "e5-small-int8",
            "Xenova/multilingual-e5-small",
            **E5,
            onnx_file="onnx/model_int8.onnx",
            dim=384,
        ),
        EmbeddingModel(
            "e5-base-int8",
            "Xenova/multilingual-e5-base",
            **E5,
            onnx_file="onnx/model_int8.onnx",
            dim=768,
        ),
        EmbeddingModel("e5-large", "intfloat/multilingual-e5-large", **E5),
        EmbeddingModel(
            "qwen3-0.6b-int8",
            "Qwen/Qwen3-Embedding-0.6B-Q",
            f"Instruct: {RETRIEVAL_TASK}\nQuery:{{text}}",
        ),
        EmbeddingModel(
            "gemma-300m",
            "google/embeddinggemma-300m",
            "task: search result | query: {text}",
            "title: none | text: {text}",
        ),
        EmbeddingModel("potion-128m", "minishlab/potion-multilingual-128M"),
    ]
}


def _register_custom(model: EmbeddingModel) -> None:
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    known = {m["model"] for m in TextEmbedding.list_supported_models()}
    if model.hf_name in known:
        return
    TextEmbedding.add_custom_model(
        model=model.hf_name,
        pooling=PoolingType.MEAN,  # e5 uses mean pooling
        normalization=True,
        sources=ModelSource(hf=model.hf_name),
        dim=model.dim,
        model_file=model.onnx_file,
    )


class Embedder:
    def __init__(
        self, model: EmbeddingModel, cache_dir: Path | None = None, threads: int | None = None
    ):
        from fastembed import TextEmbedding

        self.model = model
        if model.onnx_file:
            _register_custom(model)
        self._impl = TextEmbedding(
            model.hf_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads,
            max_length=model.max_length,
        )

    def _embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        vectors = np.asarray(list(self._impl.embed(texts, batch_size=batch_size)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self._embed([self.model.query_template.format(text=q) for q in queries], 16)

    def embed_passages(
        self, passages: Iterable[str], batch_size: int = 16, log_every: int = 500
    ) -> np.ndarray:
        texts = [self.model.passage_template.format(text=p) for p in passages]
        out, start = [], time.perf_counter()
        for i in range(0, len(texts), log_every):
            out.append(self._embed(texts[i : i + log_every], batch_size))
            done = min(i + log_every, len(texts))
            rate = done / (time.perf_counter() - start)
            log.info("%s: %d/%d passages (%.1f/s)", self.model.key, done, len(texts), rate)
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)
