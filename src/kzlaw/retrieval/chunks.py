from __future__ import annotations

from pathlib import Path

from kzlaw.corpus import Language
from kzlaw.ingest.models import Chunk


def load_chunks(chunks_dir: Path, language: Language | None = None) -> list[Chunk]:
    pattern = f"*_{language}.jsonl" if language else "*.jsonl"
    chunks: list[Chunk] = []
    for path in sorted(chunks_dir.glob(pattern)):
        with path.open(encoding="utf-8") as f:
            chunks.extend(Chunk.model_validate_json(line) for line in f if line.strip())
    if not chunks:
        raise FileNotFoundError(f"No chunks in {chunks_dir}. Run `kzlaw ingest all` first.")
    return chunks
