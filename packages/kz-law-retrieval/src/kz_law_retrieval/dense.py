"""Dense retrieval: passage embeddings cached on disk, served from Qdrant.

Qdrant runs embedded (local file storage) by default, or as a server when
a Qdrant URL is configured. One collection per embedding model; the
language is a payload field used as a filter.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from kz_law_retrieval.types import Language
from kz_law_retrieval.types import Chunk
from kz_law_retrieval.embeddings import Embedder
from kz_law_retrieval.types import Hit

log = logging.getLogger(__name__)


def embeddings_path(data_dir: Path, model_key: str, language: Language) -> Path:
    return data_dir / "embeddings" / f"{model_key}_{language}.npy"


def compute_embeddings(
    embedder: Embedder, chunks: list[Chunk], data_dir: Path, force: bool = False
) -> dict[Language, np.ndarray]:
    """Embed chunk texts per language, caching the matrix as .npy (row i = chunk i)."""
    out: dict[Language, np.ndarray] = {}
    for lang in sorted({c.language for c in chunks}):
        subset = [c for c in chunks if c.language == lang]
        path = embeddings_path(data_dir, embedder.model.key, lang)
        if path.exists() and not force:
            matrix = np.load(path)
            if len(matrix) == len(subset):
                out[lang] = matrix
                continue
            log.warning(
                "%s is stale (%d rows, %d chunks); re-embedding", path, len(matrix), len(subset)
            )
        matrix = embedder.embed_passages([c.embedding_text for c in subset])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, matrix)
        out[lang] = matrix
    return out


def make_client(data_dir: Path, url: str | None = None) -> QdrantClient:
    return QdrantClient(url=url) if url else QdrantClient(path=str(data_dir / "qdrant"))


def build_collection(
    client: QdrantClient, name: str, chunks: list[Chunk], vectors: dict[Language, np.ndarray]
) -> None:
    dim = next(iter(vectors.values())).shape[1]
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    client.create_payload_index(name, "language", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "ngr", models.PayloadSchemaType.KEYWORD)
    point_id = 0
    for lang, matrix in vectors.items():
        subset = [c for c in chunks if c.language == lang]
        for start in range(0, len(subset), 256):
            batch = subset[start : start + 256]
            client.upsert(
                name,
                points=[
                    models.PointStruct(id=point_id + i, vector=vec.tolist(), payload=c.model_dump())
                    for i, (c, vec) in enumerate(
                        zip(batch, matrix[start : start + 256], strict=True)
                    )
                ],
            )
            point_id += len(batch)
    log.info("collection %s: %d points", name, point_id)


class DenseSearcher:
    def __init__(self, embedder: Embedder, client: QdrantClient, collection: str) -> None:
        self.embedder = embedder
        self.client = client
        self.collection = collection
        self.name = f"dense:{embedder.model.key}"

    def search(
        self, query: str, language: Language, k: int = 10, code: str | None = None
    ) -> list[Hit]:
        vector = self.embedder.embed_queries([query])[0]
        must = [models.FieldCondition(key="language", match=models.MatchValue(value=language))]
        if code is not None:
            must.append(models.FieldCondition(key="ngr", match=models.MatchValue(value=code)))
        result = self.client.query_points(
            self.collection,
            query=vector.tolist(),
            limit=k,
            query_filter=models.Filter(must=must),
            with_payload=True,
        )
        return [Hit(Chunk.model_validate(p.payload), float(p.score)) for p in result.points]
