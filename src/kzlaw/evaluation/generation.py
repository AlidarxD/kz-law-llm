"""Answer-level evaluation on precomputed retrieval contexts.

Retrieval and generation are evaluated separately: `kzlaw eval contexts` stores the sources
each question would get, and `kzlaw eval generation` runs an LLM on exactly those sources. This
keeps LLM comparisons fair (same inputs) and lets generation run on a machine that has an API
key but not the vector index.

Deterministic metrics only; faithfulness by an LLM judge is in `evaluation.faithfulness`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from kz_law_retrieval import Searcher

from kzlaw.corpus import Language
from kzlaw.generation.answer import Source, build_sources, generate_answer
from kzlaw.llm.base import LLMProvider

# USD per million tokens (input, output). Check current prices before relying on cost numbers.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "gemini-2.5-flash": (0.30, 2.50),  # paid tier; the free tier costs nothing within its quota
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
}


@dataclass
class ContextRecord:
    id: str
    lang: Language
    question: str
    gold: list[tuple[str, str]]
    answerable: bool
    sources: list[Source]

    @property
    def gold_in_sources(self) -> bool:
        gold = set(self.gold)
        return any(s.key in gold for s in self.sources)


def build_contexts(
    searcher: Searcher, question_files: list[Path], out: Path, k_chunks: int = 30
) -> list[ContextRecord]:
    records = []
    for path in question_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            hits = searcher.search(q["question"], q["lang"], k=k_chunks)
            records.append(
                ContextRecord(
                    id=q["id"],
                    lang=q["lang"],
                    question=q["question"],
                    gold=[tuple(g) for g in q["gold"]],
                    answerable=q.get("answerable", True),
                    sources=build_sources(hits),
                )
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    return records


def load_contexts(path: Path) -> list[ContextRecord]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["gold"] = [tuple(g) for g in d["gold"]]
            d["sources"] = [Source(**s) for s in d["sources"]]
            records.append(ContextRecord(**d))
    return records


@dataclass
class GenerationResult:
    id: str
    lang: Language
    question: str
    answerable: bool
    gold_in_sources: bool
    answer: str
    refused: bool
    cited: list[tuple[str, str]]
    gold_cited: bool
    invalid_citations: int
    truncated: bool
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float


def load_checkpoint(path: Path | None) -> dict[str, GenerationResult]:
    """Results already produced by an interrupted run, keyed by question id."""
    if path is None or not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["cited"] = [tuple(c) for c in d["cited"]]
            done[d["id"]] = GenerationResult(**d)
    return done


def run_generation(
    llm: LLMProvider,
    contexts: list[ContextRecord],
    max_tokens: int = 4096,
    pause_s: float = 0.0,
    checkpoint: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[GenerationResult]:
    """Answer every question. With `checkpoint`, each result is appended to a JSONL file as soon
    as it exists and questions found there are skipped, so a run cut short by a quota or a
    timeout resumes instead of paying for the same answers again."""
    done = load_checkpoint(checkpoint)
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for i, rec in enumerate(contexts, 1):
        if rec.id in done:
            results.append(done[rec.id])
            continue
        try:
            answer = generate_answer(
                rec.question, rec.lang, rec.sources, llm, max_tokens=max_tokens
            )
        except Exception as exc:
            if checkpoint is None or type(exc).__name__ == "QuotaExhausted":
                raise
            # Left out of the checkpoint: the next run retries it.
            if progress:
                progress(f"[{i}/{len(contexts)}] {rec.id} FAILED {type(exc).__name__}: {exc}"[:300])
            continue
        cited = [s.key for s in answer.cited_sources]
        results.append(
            GenerationResult(
                id=rec.id,
                lang=rec.lang,
                question=rec.question,
                answerable=rec.answerable,
                gold_in_sources=rec.gold_in_sources,
                answer=answer.text,
                refused=answer.refused,
                cited=cited,
                gold_cited=bool(set(cited) & set(rec.gold)),
                invalid_citations=len(answer.invalid_citations),
                truncated=answer.truncated,
                input_tokens=answer.llm.input_tokens if answer.llm else 0,
                output_tokens=answer.llm.output_tokens if answer.llm else 0,
                latency_s=(answer.llm.latency_s or 0.0) if answer.llm else 0.0,
            )
        )
        if checkpoint:
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(results[-1]), ensure_ascii=False) + "\n")
        if progress:
            progress(f"[{i}/{len(contexts)}] {rec.id} {results[-1].latency_s:.1f}s")
        if pause_s:
            time.sleep(pause_s)
    return results


def summarize(results: list[GenerationResult], model: str | None = None) -> dict:
    def rate(xs: list[bool]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    answerable = [r for r in results if r.answerable]
    findable = [r for r in answerable if r.gold_in_sources]  # retrieval did its job
    unanswerable = [r for r in results if not r.answerable]
    tokens_in = sum(r.input_tokens or 0 for r in results)
    tokens_out = sum(r.output_tokens or 0 for r in results)
    out = {
        "n": len(results),
        # of answerable questions whose gold article was retrieved: answered citing it
        "gold_cited|retrieved": rate([r.gold_cited for r in findable]),
        "false_refusal|retrieved": rate([r.refused for r in findable]),
        # end to end, over all answerable questions
        "gold_cited|all": rate([r.gold_cited for r in answerable]),
        "answers_with_citations": rate([bool(r.cited) for r in answerable if not r.refused]),
        "invalid_citation_answers": rate([r.invalid_citations > 0 for r in results]),
        "correct_refusal|unanswerable": rate([r.refused for r in unanswerable]),
        "truncated_or_empty": rate([r.truncated or not r.answer.strip() for r in results]),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_s_p50": sorted(r.latency_s for r in results)[len(results) // 2] if results else 0,
    }
    if model in PRICES:
        p_in, p_out = PRICES[model]
        out["cost_usd"] = round(tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out, 4)
    return out
