"""Faithfulness of generated answers, judged by an LLM against the source articles.

The deterministic generation metrics check *which* articles an answer cites; they cannot tell
whether what the answer says actually follows from them. Here a judge model splits each answer
into atomic claims (numbers, deadlines, conditions, rights, obligations) and labels every claim
against the text of the articles the answering model was given:

    supported     stated or directly implied by the cited articles
    partial       right direction, but a condition, exception or number is missing or loosened
    unsupported   not in the sources (may be true in general, but the answer did not ground it)
    contradicted  the sources say otherwise

Two safeguards, because a judge is itself an LLM:

- **Calibration.** The same judge sees copies of real answers with one number altered (24 days
  becomes 51). The share of altered answers it flags is reported next to the scores; a judge
  that misses planted errors makes its "faithful" numbers meaningless.
- **Same judge for every system.** Claude and Gemini answers are judged by one model with one
  prompt. A judge may prefer its own family's style; the report names the judge so the reader
  can weigh that.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kzlaw.evaluation.generation import PRICES, ContextRecord
from kzlaw.generation.answer import Source
from kzlaw.llm.base import LLMProvider

VERDICTS = ("supported", "partial", "unsupported", "contradicted")

JUDGE_SYSTEM = """\
You audit answers produced by a legal question-answering system for Kazakhstan. You compare an \
answer with the numbered source articles it was given and report, for every factual claim, \
whether the sources support it. You never use outside knowledge of the law: a claim that is \
true in reality but absent from the sources is "unsupported". Reply with JSON only."""

JUDGE_PROMPT = """\
Sources given to the system (the answer cites them as [n]):

{sources}

Question: {question}

Answer to audit:
<answer>
{answer}
</answer>

Split the answer into atomic claims: each number, deadline, amount, condition, exception, \
right, obligation or prohibition is its own claim. Skip disclaimers, greetings, statements that \
the law does not cover something, and pure pointers such as "see article 5".

For each claim give:
- "claim": the claim, short, in the language of the answer
- "cited": the source numbers the answer attaches to it ([] if none)
- "verdict": "supported" | "partial" | "unsupported" | "contradicted", judged against ALL the \
sources above (a condition or number missing or changed makes it "partial" or "contradicted")
- "cited_support": true if the sources in "cited" alone support it, else false
- "evidence": up to 20 words quoted from the supporting or contradicting source, or ""

Return {{"claims": [...]}}. Return {{"claims": []}} if the answer makes no factual claim."""


@dataclass
class Claim:
    claim: str
    cited: list[int]
    verdict: str
    cited_support: bool
    evidence: str = ""


@dataclass
class Judgement:
    id: str
    lang: str
    claims: list[Claim] = field(default_factory=list)
    error: str | None = None
    perturbed: bool = False
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def count(self, verdict: str) -> int:
        return sum(c.verdict == verdict for c in self.claims)

    @property
    def faithful(self) -> bool:
        """No claim that the sources fail to support or contradict."""
        return self.error is None and not (self.count("unsupported") or self.count("contradicted"))


def format_sources(sources: list[Source], max_chars: int = 6000) -> str:
    parts = []
    for s in sources:
        text = s.text if len(s.text) <= max_chars else s.text[:max_chars] + " […]"
        parts.append(f"[{s.index}] {s.law_title} — {s.heading}\n{text}")
    return "\n\n".join(parts)


def parse_judgement(text: str) -> list[Claim]:
    """Claims from the judge's reply; tolerates ```json fences and prose around the object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in judge reply")
    data = json.loads(cleaned[start : end + 1])
    claims = []
    for raw in data.get("claims", []):
        verdict = str(raw.get("verdict", "")).strip().lower()
        if verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r}")
        claims.append(
            Claim(
                claim=str(raw.get("claim", "")).strip(),
                cited=[int(n) for n in raw.get("cited", []) if str(n).isdigit()],
                verdict=verdict,
                cited_support=bool(raw.get("cited_support", False)),
                evidence=str(raw.get("evidence", ""))[:300],
            )
        )
    return claims


def judge_answer(
    judge: LLMProvider,
    context: ContextRecord,
    answer: str,
    perturbed: bool = False,
    max_tokens: int = 4096,
) -> Judgement:
    prompt = JUDGE_PROMPT.format(
        sources=format_sources(context.sources), question=context.question, answer=answer
    )
    start = time.perf_counter()
    try:
        reply = judge.generate(prompt, system=JUDGE_SYSTEM, temperature=0.0, max_tokens=max_tokens)
        claims = parse_judgement(reply.text)
    except Exception as exc:  # judge failure is recorded, not fatal for the run
        if type(exc).__name__ == "QuotaExhausted":
            raise  # nothing more can be judged today; the checkpoint keeps what is done
        return Judgement(
            context.id,
            context.lang,
            error=f"{type(exc).__name__}: {exc}"[:300],
            perturbed=perturbed,
            latency_s=time.perf_counter() - start,
        )
    return Judgement(
        context.id,
        context.lang,
        claims,
        perturbed=perturbed,
        latency_s=time.perf_counter() - start,
        input_tokens=reply.input_tokens or 0,
        output_tokens=reply.output_tokens or 0,
    )


_NUMBER = re.compile(r"(?<![\d\[.,])\d{1,4}(?![\d\].,])")


def perturb(answer: str, rng: random.Random) -> str | None:
    """Alter one number outside citation markers so the claim no longer matches the law.
    None if the answer has no such number."""
    matches = list(_NUMBER.finditer(answer))
    if not matches:
        return None
    m = rng.choice(matches)
    value = int(m.group())
    new = value * 2 + 3 if value < 1000 else value + 7
    return answer[: m.start()] + str(new) + answer[m.end() :]


def _load_checkpoint(path: Path | None) -> dict[tuple[str, bool], Judgement]:
    if path is None or not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d.pop("faithful", None)
            d["claims"] = [Claim(**c) for c in d["claims"]]
            j = Judgement(**d)
            if j.error is None:  # judge failures are retried on resume
                done[(j.id, j.perturbed)] = j
    return done


def run_faithfulness(
    judge: LLMProvider,
    results: list[dict[str, Any]],
    contexts: dict[str, ContextRecord],
    calibration: int = 10,
    pause_s: float = 0.0,
    seed: int = 7,
    checkpoint: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Judgement]:
    """Judge every non-refused answer, plus `calibration` answers with a planted error.
    `checkpoint` works as in `run_generation`: finished judgements are kept and skipped."""
    answered = [r for r in results if not r["refused"] and r["answer"].strip()]
    rng = random.Random(seed)
    candidates = [(r, perturb(r["answer"], rng)) for r in answered]
    planted = [(r, p) for r, p in candidates if p]
    rng.shuffle(planted)
    jobs = [(r, r["answer"], False) for r in answered]
    jobs += [(r, altered, True) for r, altered in planted[:calibration]]

    done = _load_checkpoint(checkpoint)
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    judgements = []
    for i, (r, answer, perturbed) in enumerate(jobs, 1):
        if (r["id"], perturbed) in done:
            judgements.append(done[(r["id"], perturbed)])
            continue
        j = judge_answer(judge, contexts[r["id"]], answer, perturbed=perturbed)
        judgements.append(j)
        if checkpoint:
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(j), ensure_ascii=False) + "\n")
        if progress:
            status = j.error or f"{len(j.claims)} claims, faithful={j.faithful}"
            progress(f"[{i}/{len(jobs)}] {r['id']}{' (planted)' if perturbed else ''}: {status}")
        if pause_s:
            time.sleep(pause_s)
    return judgements


def summarize_faithfulness(
    judgements: list[Judgement], judge_model: str | None = None
) -> dict[str, Any]:
    def rate(num: float, den: float) -> float | None:
        return round(num / den, 3) if den else None

    real = [j for j in judgements if not j.perturbed and j.error is None]
    planted = [j for j in judgements if j.perturbed and j.error is None]
    claims = [c for j in real for c in j.claims]
    cited = [c for c in claims if c.cited]
    out: dict[str, Any] = {
        "answers_judged": len(real),
        "judge_errors": sum(j.error is not None for j in judgements),
        "claims": len(claims),
        # answer level: no unsupported or contradicted claim
        "faithful_answers": rate(sum(j.faithful for j in real), len(real)),
        # claim level
        **{f"claims_{v}": rate(sum(c.verdict == v for c in claims), len(claims)) for v in VERDICTS},
        # of claims carrying a citation: the cited articles alone support them
        "citation_precision": rate(sum(c.cited_support for c in cited), len(cited)),
        "claims_without_citation": rate(len(claims) - len(cited), len(claims)),
        # judge calibration: planted wrong numbers flagged as partial/unsupported/contradicted
        "calibration_n": len(planted),
        "calibration_detected": rate(
            sum(any(c.verdict != "supported" for c in j.claims) for j in planted), len(planted)
        ),
    }
    for lang in ("rus", "kaz"):
        sub = [j for j in real if j.lang == lang]
        out[f"faithful_answers_{lang}"] = rate(sum(j.faithful for j in sub), len(sub))
    out["judge_tokens_in"] = sum(j.input_tokens for j in judgements)
    out["judge_tokens_out"] = sum(j.output_tokens for j in judgements)
    if judge_model in PRICES:
        p_in, p_out = PRICES[judge_model]
        out["judge_cost_usd"] = round(
            out["judge_tokens_in"] / 1e6 * p_in + out["judge_tokens_out"] / 1e6 * p_out, 4
        )
    return out


def to_json(judgements: list[Judgement]) -> list[dict[str, Any]]:
    return [asdict(j) | {"faithful": j.faithful} for j in judgements]
