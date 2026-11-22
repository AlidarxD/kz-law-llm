"""Okapi BM25 (Lucene IDF) over a sparse term-document matrix, one index per language."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from kz_law_retrieval.types import Language
from kz_law_retrieval.types import Chunk
from kz_law_retrieval.text import expand_abbreviations, tokenize
from kz_law_retrieval.types import Hit


class _LanguageIndex:
    def __init__(self, chunks: list[Chunk], language: Language, k1: float, b: float) -> None:
        self.chunks = chunks
        self.language = language
        self.vocab: dict[str, int] = {}
        self.codes = np.asarray([c.ngr for c in chunks])
        rows, cols, tfs, lengths = [], [], [], []
        for doc_id, chunk in enumerate(chunks):
            tokens = tokenize(chunk.embedding_text, language)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                rows.append(doc_id)
                cols.append(self.vocab.setdefault(term, len(self.vocab)))
                tfs.append(tf)

        n_docs = len(chunks)
        tf = np.asarray(tfs, dtype=np.float32)
        dl = np.asarray(lengths, dtype=np.float32)[rows]
        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = k1 * (1 - b + b * dl / max(float(np.mean(lengths)), 1.0))
        weights = idf[cols] * tf * (k1 + 1) / (tf + norm)
        self.matrix = sparse.csc_matrix(
            (weights, (rows, cols)), shape=(n_docs, len(self.vocab)), dtype=np.float32
        )

    def search(self, query: str, k: int, code: str | None = None) -> list[Hit]:
        query = expand_abbreviations(query, self.language)
        term_ids = [self.vocab[t] for t in tokenize(query, self.language) if t in self.vocab]
        if not term_ids:
            return []
        counts = Counter(term_ids)
        ids = list(counts)
        scores = self.matrix[:, ids] @ np.asarray([counts[i] for i in ids], dtype=np.float32)
        scores = np.asarray(scores).ravel()
        if code is not None:
            scores = np.where(self.codes == code, scores, 0.0)
        k = min(k, int(np.count_nonzero(scores)))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


class BM25Searcher:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self._indexes: dict[str, _LanguageIndex] = {}
        for lang in sorted({c.language for c in chunks}):
            subset = [c for c in chunks if c.language == lang]
            self._indexes[lang] = _LanguageIndex(subset, lang, k1, b)

    def search(
        self, query: str, language: Language, k: int = 10, code: str | None = None
    ) -> list[Hit]:
        index = self._indexes.get(language)
        return index.search(query, k, code) if index else []
