"""Ingestion steps as plain functions, so the CLI and (later) Celery tasks share them."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from kzlaw.config import Settings
from kzlaw.corpus import Corpus, CorpusDocument, Language
from kzlaw.ingest.adilet_client import AdiletClient, download, raw_path
from kzlaw.ingest.chunker import chunk_document
from kzlaw.ingest.models import LawDocument
from kzlaw.ingest.parser import parse_document

log = logging.getLogger(__name__)


@dataclass
class DocStats:
    ngr: str
    language: Language
    articles: int
    repealed: int
    chunks: int


def download_all(settings: Settings, corpus: Corpus, force: bool = False) -> list[Path]:
    paths = []
    with AdiletClient(
        settings.adilet_base_url, settings.adilet_timeout_s, settings.adilet_delay_s
    ) as client:
        for doc in corpus.documents:
            for lang in corpus.languages:
                paths.append(download(client, settings.raw_dir, doc.ngr, lang, force=force))
    return paths


def parse_one(settings: Settings, ngr: str, language: Language) -> LawDocument:
    raw = json.loads(raw_path(settings.raw_dir, ngr, language).read_text(encoding="utf-8"))
    law = parse_document(raw, language)
    out = settings.parsed_dir / f"{ngr}_{language}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(law.model_dump_json(indent=1), encoding="utf-8")
    return law


def chunk_one(settings: Settings, entry: CorpusDocument, law: LawDocument) -> int:
    chunks = chunk_document(
        law,
        max_chars=settings.chunk_max_chars,
        overlap=settings.chunk_overlap_paragraphs,
        include_preamble=entry.include_preamble,
    )
    out = settings.chunks_dir / f"{law.ngr}_{law.language}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
    return len(chunks)


def parse_and_chunk_all(settings: Settings, corpus: Corpus) -> list[DocStats]:
    stats = []
    for entry in corpus.documents:
        for lang in corpus.languages:
            if not raw_path(settings.raw_dir, entry.ngr, lang).exists():
                log.warning("skip %s (%s): not downloaded", entry.ngr, lang)
                continue
            law = parse_one(settings, entry.ngr, lang)
            n_chunks = chunk_one(settings, entry, law)
            stats.append(
                DocStats(
                    ngr=entry.ngr,
                    language=lang,
                    articles=len(law.articles),
                    repealed=sum(a.repealed for a in law.articles),
                    chunks=n_chunks,
                )
            )
    return stats


def build_index(
    settings: Settings, model: str | None = None, force: bool = False
) -> tuple[str, int]:
    """Embed all chunks with an ONNX model and load them into Qdrant.

    Returns the collection name and the number of chunks indexed."""
    from kz_law_retrieval import collection_name, load_chunks
    from kz_law_retrieval.dense import build_collection, compute_embeddings, make_client
    from kz_law_retrieval.embeddings import MODELS, Embedder

    key = model or settings.embedding_model
    if key not in MODELS:
        raise ValueError(f"Unknown embedding model {key!r}; choose from {sorted(MODELS)}")
    chunks = load_chunks(settings.chunks_dir)
    embedder = Embedder(MODELS[key], settings.models_cache_dir, settings.onnx_threads)
    vectors = compute_embeddings(embedder, chunks, settings.data_dir, force=force)
    client = make_client(settings.data_dir, settings.qdrant_url)
    build_collection(client, collection_name(key), chunks, vectors)
    return collection_name(key), len(chunks)
