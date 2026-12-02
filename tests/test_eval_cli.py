"""`kzlaw eval generation` / `kzlaw eval faithfulness` end to end with fake LLMs: an
interrupted run leaves a checkpoint, the rerun resumes from it and writes the report."""

import json
from dataclasses import asdict

import pytest
from typer.testing import CliRunner

from kzlaw import cli
from kzlaw.evaluation.generation import ContextRecord
from kzlaw.generation.answer import Source
from kzlaw.llm.base import LLMResponse

SRC = Source(1, "TK", "88", "Трудовой кодекс", "Статья 88", "https://x", "Отпуск 24 дня.")


class FlakyLLM:
    name, model = "fake", "fake-model"

    def __init__(self, fail_on=(), text="Отпуск 24 дня [1]."):
        self.fail_on, self.text, self.n = set(fail_on), text, 0

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=4096):
        self.n += 1
        if self.n in self.fail_on:
            raise RuntimeError("503 overloaded")
        return LLMResponse(text=self.text, model=self.model, provider=self.name, latency_s=0.1)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    contexts = tmp_path / "contexts.jsonl"
    recs = [
        ContextRecord(f"q{i}", "rus", "Сколько дней отпуска?", [("TK", "88")], True, [SRC])
        for i in range(3)
    ]
    contexts.write_text("\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in recs))
    return tmp_path


def test_generation_resumes_after_failures(workdir, monkeypatch):
    llms = iter([FlakyLLM(fail_on={2}), FlakyLLM()])
    monkeypatch.setattr("kzlaw.llm.get_llm", lambda *a, **k: next(llms))
    runner = CliRunner()
    args = ["eval", "generation", "--contexts", "contexts.jsonl", "--out", "gen.json"]

    first = runner.invoke(cli.app, args)
    assert first.exit_code == 1
    assert "[2/3] q1 FAILED" in first.output
    assert not (workdir / "gen.json").exists()
    assert len((workdir / "gen.partial.jsonl").read_text().splitlines()) == 2

    second = runner.invoke(cli.app, args)
    assert second.exit_code == 0, second.output
    report = json.loads((workdir / "gen.json").read_text())
    assert [r["id"] for r in report["results"]] == ["q0", "q1", "q2"]
    assert report["summary"]["gold_cited|all"] == 1.0
    assert not (workdir / "gen.partial.jsonl").exists()


def test_faithfulness_report(workdir, monkeypatch):
    gen = {
        "model": "fake-model",
        "results": [
            {"id": f"q{i}", "refused": False, "answer": "Отпуск 24 дня [1]."} for i in range(3)
        ],
    }
    (workdir / "gen.json").write_text(json.dumps(gen, ensure_ascii=False))
    verdict = json.dumps(
        {
            "claims": [
                {"claim": "24 дня", "cited": [1], "verdict": "supported", "cited_support": True}
            ]
        }
    )
    monkeypatch.setattr("kzlaw.llm.get_llm", lambda *a, **k: FlakyLLM(text=verdict))
    result = CliRunner().invoke(
        cli.app,
        ["eval", "faithfulness", "gen.json", "--contexts", "contexts.jsonl", "--out", "f.json"],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((workdir / "f.json").read_text())
    assert report["answers_from"] == "fake-model"
    assert report["summary"]["faithful_answers"] == 1.0
    assert report["summary"]["calibration_n"] == 3
    assert not (workdir / "f.partial.jsonl").exists()


def test_judge_model_option_overrides_the_configured_model(workdir, monkeypatch):
    seen = {}

    def fake_get_llm(provider, settings):
        seen[provider] = settings.anthropic_model
        verdict = json.dumps({"claims": []})
        return FlakyLLM(text=verdict)

    monkeypatch.setattr("kzlaw.llm.get_llm", fake_get_llm)
    gen = {"model": "m", "results": [{"id": "q0", "refused": False, "answer": "Ответ [1]."}]}
    (workdir / "gen.json").write_text(json.dumps(gen, ensure_ascii=False))
    args = ["eval", "faithfulness", "gen.json", "--contexts", "contexts.jsonl"]
    args += ["--judge", "anthropic", "--judge-model", "claude-sonnet-5-5", "--out", "f.json"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert seen == {"anthropic": "claude-sonnet-5-5"}
