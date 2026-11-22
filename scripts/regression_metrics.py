"""Collect retrieval and answer-contract metrics into one JSON file, so a refactor can be
checked for regressions without paid LLM calls.

Retrieval: article-level metrics from `kzlaw eval retrieval` reports (latency excluded).
Answers: the stored Claude Haiku v2 answers are re-scored offline against freshly built
contexts (`kzlaw eval contexts`) with the app's own citation and refusal checks. Identical
contexts + identical checks => identical refusal and citation-validity numbers.

    python scripts/regression_metrics.py <retrieval_dir> <contexts.jsonl> <out.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kzlaw.evaluation.generation import load_contexts
from kzlaw.generation.answer import is_refusal, parse_citations

ANSWERS = Path("eval/results/generation_claude-haiku-5-5_v2.json")
REFERENCE_CONTEXTS = Path("eval/contexts.jsonl")


def retrieval_metrics(results_dir: Path) -> dict:
    out = {}
    for path in sorted(results_dir.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        out[report["method"]] = {
            lang: {k: round(v, 4) for k, v in m.items() if k != "latency_ms_p50"}
            for lang, m in report["metrics"].items()
        }
        out[report["method"]]["ranked"] = {r["id"]: r["ranked"] for r in report["results"]}
    return out


def answer_metrics(contexts_path: Path) -> dict:
    contexts = {r.id: r for r in load_contexts(contexts_path)}
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))["results"]
    rows = []
    for a in answers:
        rec = contexts[a["id"]]
        by_index = {s.index: s for s in rec.sources}
        valid, invalid = parse_citations(a["answer"], set(by_index))
        cited = {by_index[i].key for i in valid}
        rows.append(
            {
                "answerable": rec.answerable,
                "gold_in_sources": rec.gold_in_sources,
                "refused": is_refusal(a["answer"], rec.lang),
                "gold_cited": bool(cited & set(rec.gold)),
                "invalid": len(invalid),
            }
        )

    def rate(xs: list[bool]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    answerable = [r for r in rows if r["answerable"]]
    findable = [r for r in answerable if r["gold_in_sources"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "n": len(rows),
        "gold_in_sources": f"{len(findable)}/{len(answerable)}",
        "gold_cited|retrieved": rate([r["gold_cited"] for r in findable]),
        "gold_cited|all": rate([r["gold_cited"] for r in answerable]),
        "false_refusal|retrieved": rate([r["refused"] for r in findable]),
        "correct_refusal|unanswerable": rate([r["refused"] for r in unanswerable]),
        "invalid_citation_answers": rate([r["invalid"] > 0 for r in rows]),
    }


def context_signature(path: Path) -> dict[str, list[list[str]]]:
    return {r.id: [list(s.key) for s in r.sources] for r in load_contexts(path)}


def main(results_dir: str, contexts: str, out: str) -> None:
    sig = context_signature(Path(contexts))
    payload = {
        "retrieval": retrieval_metrics(Path(results_dir)),
        "answers": answer_metrics(Path(contexts)),
        "contexts_match_committed": sig == context_signature(REFERENCE_CONTEXTS),
        "context_sources": sig,
    }
    Path(out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {m: v["all"] for m, v in payload["retrieval"].items()}
    print(
        json.dumps(
            {
                "retrieval": summary,
                "answers": payload["answers"],
                "contexts_match_committed": payload["contexts_match_committed"],
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
