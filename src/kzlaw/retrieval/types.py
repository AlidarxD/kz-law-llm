from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kzlaw.corpus import Language
from kzlaw.ingest.models import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def article_key(self) -> tuple[str, str]:
        return self.chunk.ngr, self.chunk.article_number


class Searcher(Protocol):
    name: str

    def search(self, query: str, language: Language, k: int = 10) -> list[Hit]: ...
