import json
import random

import pytest

from kzlaw.evaluation.faithfulness import (
    Claim,
    Judgement,
    format_sources,
    judge_answer,
    parse_judgement,
    perturb,
    run_faithfulness,
    summarize_faithfulness,
)
from kzlaw.evaluation.generation import ContextRecord
from kzlaw.generation.answer import Source
from kzlaw.llm.base import LLMResponse

SRC = Source(
    index=1,
    ngr="K1500000414",
    article_number="88",
    law_title="Трудовой кодекс",
    heading="Статья 88. Ежегодный отпуск",
    url="https://adilet.zan.kz/rus/docs/K1500000414#z88",
    text="Оплачиваемый ежегодный трудовой отпуск предоставляется продолжительностью 24 дня.",
)
CTX = ContextRecord(
    id="ru-01",
    lang="rus",
    question="Сколько дней отпуска?",
    gold=[("K1500000414", "88")],
    answerable=True,
    sources=[SRC],
)


def reply(claims):
    return json.dumps({"claims": claims}, ensure_ascii=False)


def claim(verdict="supported", cited=(1,), cited_support=True):
    return {
        "claim": "Отпуск 24 дня",
        "cited": list(cited),
        "verdict": verdict,
        "cited_support": cited_support,
        "evidence": "продолжительностью 24 дня",
    }


class ScriptedJudge:
    name, model = "fake", "judge-model"

    def __init__(self, decide):
        self.decide = decide
        self.prompts = []

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=4096):
        self.prompts.append(prompt)
        return LLMResponse(text=self.decide(prompt), model=self.model, provider=self.name)


def test_parse_tolerates_fences_and_prose():
    text = "Here you go:\n```json\n" + reply([claim(), claim("partial")]) + "\n```"
    claims = parse_judgement(text)
    assert [c.verdict for c in claims] == ["supported", "partial"]
    assert claims[0].cited == [1]
    assert parse_judgement('{"claims": []}') == []


@pytest.mark.parametrize("bad", ["no json here", '{"claims": [{"verdict": "maybe"}]}', "{oops}"])
def test_parse_rejects_malformed_replies(bad):
    with pytest.raises(ValueError):
        parse_judgement(bad)


def test_judge_sees_sources_question_and_answer():
    judge = ScriptedJudge(lambda p: reply([claim()]))
    j = judge_answer(judge, CTX, "Отпуск составляет 24 дня [1].")
    assert j.faithful and j.error is None
    prompt = judge.prompts[0]
    assert "[1] Трудовой кодекс — Статья 88" in prompt
    assert "Сколько дней отпуска?" in prompt
    assert "<answer>\nОтпуск составляет 24 дня [1].\n</answer>" in prompt


def test_judge_failure_is_recorded_not_raised():
    j = judge_answer(ScriptedJudge(lambda p: "I cannot comply"), CTX, "ответ")
    assert j.error and not j.faithful


def test_unsupported_or_contradicted_claim_makes_answer_unfaithful():
    assert not Judgement("a", "rus", [Claim("x", [1], "unsupported", False)]).faithful
    assert not Judgement("a", "rus", [Claim("x", [1], "contradicted", False)]).faithful
    assert Judgement("a", "rus", [Claim("x", [1], "partial", True)]).faithful


def test_perturb_changes_a_number_but_not_citation_markers():
    rng = random.Random(0)
    altered = perturb("Отпуск 24 календарных дня [1], для инвалидов 30 дней [2].", rng)
    assert altered is not None
    assert "[1]" in altered and "[2]" in altered
    assert altered != "Отпуск 24 календарных дня [1], для инвалидов 30 дней [2]."
    assert perturb("Без чисел, только ссылка [3].", rng) is None


def test_run_judges_answers_and_planted_errors_then_summarizes():
    def decide(prompt):
        answer = prompt.split("<answer>")[1]
        if "51" in answer:  # the planted number 24 -> 51
            return reply([claim("contradicted", cited_support=False)])
        if "уволить" in answer:
            return reply([claim(), claim("unsupported", cited=(), cited_support=False)])
        return reply([claim()])

    results = [
        {"id": "ru-01", "refused": False, "answer": "Отпуск 24 дня [1]."},
        {
            "id": "ru-01",
            "refused": False,
            "answer": "Отпуск 24 дня [1], можно уволить без причины.",
        },
        {"id": "ru-01", "refused": True, "answer": "Нет ответа в законе."},
    ]
    judge = ScriptedJudge(decide)
    judgements = run_faithfulness(judge, results, {"ru-01": CTX}, calibration=1)
    assert len(judgements) == 3  # 2 answered + 1 planted; the refusal is skipped
    s = summarize_faithfulness(judgements)
    assert s["answers_judged"] == 2
    assert s["faithful_answers"] == 0.5
    assert s["claims"] == 3
    assert s["claims_unsupported"] == round(1 / 3, 3)
    assert s["citation_precision"] == 1.0
    assert s["claims_without_citation"] == round(1 / 3, 3)
    assert (s["calibration_n"], s["calibration_detected"]) == (1, 1.0)
    assert s["faithful_answers_rus"] == 0.5 and s["faithful_answers_kaz"] is None


def test_long_sources_are_truncated_for_the_judge():
    long = Source(**{**SRC.__dict__, "text": "а" * 10_000})
    assert format_sources([long], max_chars=100).endswith("а […]")


def test_faithfulness_checkpoint_resumes_and_retries_failures(tmp_path):
    calls = []

    def decide(prompt):
        calls.append(prompt)
        return "not json" if len(calls) == 2 else reply([claim()])

    results = [
        {"id": "ru-01", "refused": False, "answer": "Отпуск 24 дня [1]."},
        {"id": "ru-02", "refused": False, "answer": "Отпуск 24 дня [1]."},
    ]
    ctx = {"ru-01": CTX, "ru-02": CTX}
    ckpt = tmp_path / "f.partial.jsonl"
    first = run_faithfulness(ScriptedJudge(decide), results, ctx, calibration=0, checkpoint=ckpt)
    assert [j.error is None for j in first] == [True, False]
    calls.clear()
    second = run_faithfulness(ScriptedJudge(decide), results, ctx, calibration=0, checkpoint=ckpt)
    assert len(calls) == 1  # only the failed judgement is redone
    assert all(j.error is None for j in second)


def test_summary_reports_judge_tokens_and_cost():
    j = Judgement("a", "rus", [Claim("x", [1], "supported", True)], input_tokens=1_000_000)
    j.output_tokens = 100_000
    s = summarize_faithfulness([j], "claude-sonnet-5-5")
    assert (s["judge_tokens_in"], s["judge_tokens_out"]) == (1_000_000, 100_000)
    assert s["judge_cost_usd"] == 3.0  # 1M x $2 + 0.1M x $10
    assert "judge_cost_usd" not in summarize_faithfulness([j], "unknown-model")
