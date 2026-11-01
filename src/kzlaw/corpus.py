from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Language = Literal["rus", "kaz"]


class CorpusDocument(BaseModel):
    ngr: str = Field(description="Adilet document code, e.g. K1500000414")
    short_name: str
    include_preamble: bool = False


class Corpus(BaseModel):
    languages: list[Language] = ["rus", "kaz"]
    documents: list[CorpusDocument]

    def get(self, ngr: str) -> CorpusDocument:
        for doc in self.documents:
            if doc.ngr == ngr:
                return doc
        raise KeyError(f"{ngr} is not in the corpus")


def load_corpus(path: Path) -> Corpus:
    with path.open(encoding="utf-8") as f:
        return Corpus.model_validate(yaml.safe_load(f))
