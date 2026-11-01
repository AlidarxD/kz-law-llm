"""Article-level retrieval metrics.

A legal answer is grounded in an *article*, so several chunks of one article count once:
the ranked chunk list is collapsed to a ranked article list before scoring.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from kzlaw.corpus import Language
from kzlaw.retrieval.types import Hit, Searcher

ArticleKey = tuple[str, str]
KS = (1, 3, 5, 10)


@dataclass
class Question:
    id: str
    lang: Language
    question: str
    gold: list[ArticleKey]


@dataclass
class QuestionResult:
    id: str
    lang: Language
    question: str
    gold: list[ArticleKey]
    ranked: list[ArticleKey]
    rank: int | None  # 1-based rank of the first gold article within the cutoff
    latency_ms: float


@dataclass
class Report:
    method: str
    results: list[QuestionResult] = field(default_factory=list)

    def metrics(self, lang: Language | None = None) -> dict[str, float]:
        rs = [r for r in self.results if lang is None or r.lang == lang]
        if not rs:
            return {}
        out = {
            f"hit@{k}": sum(r.rank is not None and r.rank <= k for r in rs) / len(rs) for k in KS
        }
        out["mrr@10"] = sum(1 / r.rank for r in rs if r.rank and r.rank <= 10) / len(rs)
        out["latency_ms_p50"] = sorted(r.latency_ms for r in rs)[len(rs) // 2]
        out["n"] = len(rs)
        return out

    def to_json(self) -> dict:
        return {
            "method": self.method,
            "metrics": {
                "all": self.metrics(),
                "rus": self.metrics("rus"),
                "kaz": self.metrics("kaz"),
            },
            "results": [r.__dict__ for r in self.results],
        }


def load_questions(path: Path) -> list[Question]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                out.append(
                    Question(q["id"], q["lang"], q["question"], [tuple(g) for g in q["gold"]])
                )
    return out


def dedupe_articles(hits: list[Hit]) -> list[ArticleKey]:
    seen: dict[ArticleKey, None] = {}
    for hit in hits:
        seen.setdefault(hit.article_key, None)
    return list(seen)


def first_gold_rank(ranked: list[ArticleKey], gold: list[ArticleKey]) -> int | None:
    gold_set = set(gold)
    for i, key in enumerate(ranked, start=1):
        if key in gold_set:
            return i
    return None


def evaluate(searcher: Searcher, questions: list[Question], k_chunks: int = 30) -> Report:
    report = Report(method=searcher.name)
    for q in questions:
        start = time.perf_counter()
        hits = searcher.search(q.question, q.lang, k=k_chunks)
        latency_ms = (time.perf_counter() - start) * 1000
        ranked = dedupe_articles(hits)[:10]
        report.results.append(
            QuestionResult(
                id=q.id,
                lang=q.lang,
                question=q.question,
                gold=q.gold,
                ranked=ranked,
                rank=first_gold_rank(ranked, q.gold),
                latency_ms=latency_ms,
            )
        )
    return report
