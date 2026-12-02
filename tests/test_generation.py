from kz_law_retrieval import Hit

from kzlaw.evaluation.generation import (
    ContextRecord,
    load_contexts,
    run_generation,
    summarize,
)
from kzlaw.generation.answer import (
    build_sources,
    format_answer,
    generate_answer,
    parse_citations,
)
from kzlaw.generation.prompts import REFUSAL, system_prompt
from kzlaw.llm.base import LLMResponse
from tests.test_retrieval import chunk


class FakeLLM:
    name = "fake"
    model = "fake-model"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=4096):
        self.calls.append((prompt, system))
        text = self.reply(prompt) if callable(self.reply) else self.reply
        stop = "max_tokens" if text == "" else "end_turn"
        return LLMResponse(text, self.model, self.name, 100, 20, 0.1, stop)


HITS = [
    Hit(chunk("TK", "88", "Отпуск 24 календарных дня.", idx=0), 3),
    Hit(chunk("TK", "89", "Дополнительные отпуска.", idx=0), 2),
    Hit(chunk("TK", "88", "Продолжение статьи.", idx=1), 1),
]


def test_sources_merge_chunks_of_one_article_in_order():
    sources = build_sources(HITS)
    assert [s.key for s in sources] == [("TK", "88"), ("TK", "89")]
    assert sources[0].text == "Отпуск 24 календарных дня.\nПродолжение статьи."
    assert sources[0].render().startswith("[1] Закон — Статья 88")
    assert len(build_sources(HITS, max_articles=1)) == 1


def test_parse_citations():
    assert parse_citations("А [1]. Б [2][1]. В [7].", {1, 2, 3}) == ([1, 2], [7])
    assert parse_citations("[1] [2]", {2}) == ([2], [1])


def test_answer_with_citations():
    llm = FakeLLM("Положено 24 дня [1].")
    ans = generate_answer("Сколько дней отпуска?", "rus", build_sources(HITS), llm)
    assert ans.cited == [1] and not ans.refused and not ans.invalid_citations
    prompt, system = llm.calls[0]
    assert "[2] Закон — Статья 89" in prompt and "QUESTION: Сколько дней отпуска?" in prompt
    assert REFUSAL["rus"] in system and "Russian" in system
    assert "https://example" in format_answer(ans)


def test_refusal_detection_and_no_call_without_sources():
    llm = FakeLLM(REFUSAL["kaz"])
    ans = generate_answer("Сұрақ?", "kaz", build_sources(HITS), llm)
    assert ans.refused and ans.cited == []
    empty = generate_answer("Вопрос?", "rus", [], llm)
    assert empty.refused and len(llm.calls) == 1  # no LLM call without sources
    assert "Kazakh" in system_prompt("kaz")


def test_refusal_may_be_followed_by_related_norms():
    reply = f"{REFUSAL['rus']} Статья 68 говорит только о рабочем времени [1]."
    ans = generate_answer("Пенсионный возраст?", "rus", build_sources(HITS), FakeLLM(reply))
    assert ans.refused and ans.cited == [1]
    # "no answer" phrased differently, or in the middle, is not the agreed refusal
    other = "Источники про пенсию молчат. " + REFUSAL["rus"]
    assert not generate_answer("?", "rus", build_sources(HITS), FakeLLM(other)).refused


def test_truncated_answer_is_flagged():
    ans = generate_answer("?", "kaz", build_sources(HITS), FakeLLM(""))
    assert ans.truncated and not ans.refused


def test_generation_metrics(tmp_path):
    sources = build_sources(HITS)
    records = [
        ContextRecord("a", "rus", "отпуск?", [("TK", "88")], True, sources),
        ContextRecord("b", "rus", "другое?", [("TK", "88")], True, sources[1:]),
        ContextRecord("c", "rus", "пенсия?", [], False, sources),
    ]

    def reply(prompt):
        if "отпуск?" in prompt:
            return "24 дня [1]."
        if "пенсия?" in prompt:
            return REFUSAL["rus"]
        return "Что-то [1][9]."

    results = run_generation(FakeLLM(reply), records)
    s = summarize(results, "claude-haiku-5-5")
    assert s["gold_cited|retrieved"] == 1.0  # only "a" had the gold article in sources
    assert s["gold_cited|all"] == 0.5
    assert s["correct_refusal|unanswerable"] == 1.0
    assert s["invalid_citation_answers"] == round(1 / 3, 3)
    assert s["tokens_in"] == 300 and s["cost_usd"] > 0
    assert s["truncated_or_empty"] == 0.0

    # contexts survive a JSONL round trip
    import json
    from dataclasses import asdict

    path = tmp_path / "ctx.jsonl"
    path.write_text("\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in records))
    loaded = load_contexts(path)
    assert loaded[0].sources[0].key == ("TK", "88") and loaded[0].gold_in_sources


def test_generation_checkpoint_skips_finished_questions(tmp_path):
    from kzlaw.evaluation.generation import ContextRecord, run_generation
    from kzlaw.generation.answer import Source

    src = Source(1, "TK", "88", "Трудовой кодекс", "Статья 88", "https://x", "Отпуск 24 дня.")
    recs = [
        ContextRecord(f"q{i}", "rus", "Сколько дней отпуска?", [("TK", "88")], True, [src])
        for i in range(3)
    ]
    ckpt = tmp_path / "g.partial.jsonl"
    llm = FakeLLM("Отпуск 24 дня [1].")
    run_generation(llm, recs[:2], checkpoint=ckpt)
    assert len(llm.calls) == 2
    messages = []
    results = run_generation(llm, recs, checkpoint=ckpt, progress=messages.append)
    assert len(llm.calls) == 3  # only q2 is new
    assert [r.id for r in results] == ["q0", "q1", "q2"]
    assert results[0].cited == [("TK", "88")]
    assert len(messages) == 1 and messages[0].startswith("[3/3] q2 ")
