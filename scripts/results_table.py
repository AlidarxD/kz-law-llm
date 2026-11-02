"""Print the retrieval results in eval/results/*.json as a Markdown table for the README."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ORDER = ["bm25", "potion-128m", "e5-small-int8", "e5-base-int8"]


def sort_key(method: str) -> tuple[int, int, str]:
    model = next((i for i, m in enumerate(ORDER) if m in method), 0)
    kind = 0 if method == "bm25" else 1 if method.startswith("dense") else 2
    return model, kind + ("rerank" in method), method


def main(results_dir: str = "eval/results") -> None:
    rows = []
    for path in Path(results_dir).glob("*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" in report:
            rows.append(report)
    rows.sort(key=lambda r: sort_key(r["method"]))
    print("| Method | hit@1 | hit@5 | hit@10 | MRR@10 | hit@5 RU | hit@5 KZ | p50 latency |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        a, ru, kz = r["metrics"]["all"], r["metrics"]["rus"], r["metrics"]["kaz"]
        ms = a["latency_ms_p50"]
        latency = f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"
        print(
            f"| {r['method']} | {a['hit@1']:.2f} | {a['hit@5']:.2f} | {a['hit@10']:.2f} | "
            f"{a['mrr@10']:.3f} | {ru['hit@5']:.2f} | {kz['hit@5']:.2f} | {latency} |"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
