"""HTTP API with a real BM25 retriever over a small corpus and a fake LLM."""

import pytest
from fastapi.testclient import TestClient
from kz_law_retrieval import Retriever
from kz_law_retrieval.bm25 import BM25Searcher

from kzlaw.api.app import IndexNotReady, Pipeline, create_app
from kzlaw.api.schemas import JobResponse
from kzlaw.config import Settings
from kzlaw.generation.prompts import REFUSAL
from tests.test_generation import FakeLLM
from tests.test_retrieval import CHUNKS

ADMIN = "admin-" + "x" * 32


class FakeQueue:
    def __init__(self):
        self.enqueued = []

    def enqueue(self, kind, **kwargs):
        self.enqueued.append((kind, kwargs))
        return f"job-{len(self.enqueued)}"

    def status(self, job_id):
        return JobResponse(id=job_id, state="PROGRESS", step="download")


def settings(**kw):
    return Settings(_env_file=None, api_method="bm25", **kw)


def make_client(reply="Отпуск составляет 24 календарных дня [1].", llm_error=None, **kw):
    llm = FakeLLM(reply)
    if llm_error:
        llm.generate = lambda *a, **k: (_ for _ in ()).throw(llm_error)
    s = settings(**kw)
    pipe = Pipeline(
        s,
        retriever_factory=lambda: Retriever(CHUNKS, BM25Searcher(CHUNKS)),
        llm_factory=lambda: llm,
    )
    queue = FakeQueue()
    return TestClient(create_app(s, pipe, jobs=queue)), llm, queue


@pytest.fixture
def client():
    c, _, _ = make_client()
    return c


def test_health_and_readiness(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "acts": 3}  # TK ru, NK ru, TK kk


def test_not_ready_without_index(tmp_path):
    s = settings(data_dir=tmp_path)
    c = TestClient(create_app(s, Pipeline(s)))
    assert c.get("/readyz").status_code == 503
    r = c.get("/v1/search", params={"q": "отпуск"})
    assert r.status_code == 503
    assert "kzlaw ingest all" in r.json()["detail"]


def test_search_detects_language_and_returns_articles(client):
    r = client.get("/v1/search", params={"q": "ежегодный отпуск"})
    assert r.status_code == 200
    data = r.json()
    assert data["language"] == "ru"
    assert data["method"] == "bm25"
    top = data["results"][0]
    assert (top["code"], top["number"]) == ("TK", "88")
    assert top["snippet"].startswith("Ежегодный")

    kk = client.get("/v1/search", params={"q": "еңбек демалысы"}).json()
    assert kk["language"] == "kk"
    assert kk["results"][0]["number"] == "88"


def test_search_filters_by_act(client):
    r = client.get("/v1/search", params={"q": "налог отпуск", "code": "NK"}).json()
    assert {x["code"] for x in r["results"]} == {"NK"}


def test_search_validates_parameters(client):
    assert client.get("/v1/search", params={"q": "x"}).status_code == 422
    assert client.get("/v1/search", params={"q": "отпуск", "k": 50}).status_code == 422
    assert client.get("/v1/search", params={"q": "отпуск", "lang": "en"}).status_code == 422


def test_article_lookup(client):
    r = client.get("/v1/articles/TK/77", params={"lang": "kk"})
    assert r.status_code == 200
    assert r.json()["text"].startswith("Үстеме")
    assert client.get("/v1/articles/TK/999").status_code == 404


def test_codes(client):
    codes = client.get("/v1/codes").json()
    assert {(c["code"], c["language"]) for c in codes} == {("TK", "ru"), ("NK", "ru"), ("TK", "kk")}


def test_ask_returns_answer_with_checked_citations():
    c, llm, _ = make_client()
    r = c.post("/v1/ask", json={"question": "Сколько дней ежегодного отпуска?"})
    assert r.status_code == 200
    data = r.json()
    assert data["language"] == "ru"
    assert data["refused"] is False
    assert [(x["code"], x["number"]) for x in data["citations"]] == [("TK", "88")]
    assert data["sources"][0]["url"].startswith("https://")
    assert data["invalid_citations"] == []
    assert data["model"] == "fake-model"
    assert "юридической консультацией" in data["disclaimer"]
    prompt, _system = llm.calls[0]
    assert "Ежегодный оплачиваемый трудовой отпуск" in prompt


def test_ask_reports_refusal_and_invalid_citations():
    c, _, _ = make_client(reply=REFUSAL["rus"] + " См. также [7].")
    data = c.post("/v1/ask", json={"question": "Положен ли отпуск пенсионерам?"}).json()
    assert data["refused"] is True
    assert data["sources"]  # articles were found, the model said they do not answer
    assert data["citations"] == []
    assert data["invalid_citations"] == [7]


def test_ask_in_kazakh_uses_kazakh_sources():
    c, llm, _ = make_client(reply="Демалыс 24 күн [1].")
    data = c.post("/v1/ask", json={"question": "Жыл сайынғы еңбек демалысы неше күн?"}).json()
    assert data["language"] == "kk"
    assert "Заң кеңесі емес" in data["disclaimer"]
    assert "Жыл сайынғы ақы төленетін" in llm.calls[0][0]


def test_ask_validates_input():
    c, _, _ = make_client(api_max_question_chars=50)
    assert c.post("/v1/ask", json={"question": "ok"}).status_code == 422
    assert c.post("/v1/ask", json={"question": "отпуск " * 20}).status_code == 422
    assert c.post("/v1/ask", json={"question": "отпуск", "extra": 1}).status_code == 200


def test_llm_failure_is_a_bad_gateway_without_details():
    c, _, _ = make_client(llm_error=RuntimeError("secret upstream detail"))
    r = c.post("/v1/ask", json={"question": "Сколько дней отпуска?"})
    assert r.status_code == 502
    assert "secret" not in r.text


def test_missing_llm_configuration_is_unavailable():
    s = settings()

    def no_key():
        raise RuntimeError("GOOGLE_API_KEY is not set")

    pipe = Pipeline(s, lambda: Retriever(CHUNKS, BM25Searcher(CHUNKS)), no_key)
    r = TestClient(create_app(s, pipe)).post("/v1/ask", json={"question": "Сколько дней отпуска?"})
    assert r.status_code == 503


def test_job_endpoints_are_hidden_without_admin_token(client):
    assert client.post("/v1/jobs/ingest").status_code == 404
    assert client.get("/v1/jobs/abc").status_code == 404


def test_job_endpoints_require_the_admin_token():
    c, _, queue = make_client(api_admin_token=ADMIN)
    assert c.post("/v1/jobs/ingest").status_code == 401
    bad = {"authorization": "Bearer wrong"}
    assert c.post("/v1/jobs/ingest", headers=bad).status_code == 401
    ok = {"authorization": f"Bearer {ADMIN}"}
    r = c.post("/v1/jobs/ingest", json={"force": True}, headers=ok)
    assert r.status_code == 202
    assert r.json() == {
        "id": "job-1",
        "state": "PENDING",
        "step": None,
        "result": None,
        "error": None,
    }
    assert c.post("/v1/jobs/index", json={"model": "e5-base-int8"}, headers=ok).status_code == 202
    assert queue.enqueued == [
        ("ingest", {"force": True}),
        ("build_index", {"model": "e5-base-int8", "force": False}),
    ]
    assert c.get("/v1/jobs/job-1", headers=ok).json()["step"] == "download"


def test_demo_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<title>KZ Law RAG</title>" in r.text
    assert "innerHTML" not in r.text  # LLM output is inserted as text only


def test_openapi_lists_the_public_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/v1/search", "/v1/ask", "/v1/articles/{code}/{number}", "/v1/codes"} <= set(paths)


def test_question_without_any_matching_article_is_refused_without_llm():
    c, llm, _ = make_client()
    data = c.post("/v1/ask", json={"question": "Какой пенсионный возраст?"}).json()
    assert data["refused"] is True
    assert data["sources"] == []
    assert llm.calls == []


def test_index_not_ready_message():
    assert "ingest" in str(IndexNotReady("no chunks; run `kzlaw ingest all`"))
