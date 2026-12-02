import pytest

pytest.importorskip("google.genai")

from google.genai import errors  # noqa: E402

from kzlaw.llm.gemini import GeminiProvider  # noqa: E402


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class Resp:
    text = "ok"
    usage_metadata = None
    candidates = []


def provider(outcomes):
    p = GeminiProvider("gemini-test", api_key="test-key", max_retries=3)
    p._client = type("C", (), {"models": FakeModels(outcomes)})()
    p.slept = []
    p._sleep = p.slept.append
    return p


def api_error(code, body=None):
    return errors.APIError(code, body or {"error": {"code": code, "message": "x"}})


def test_rate_limit_is_retried_with_the_suggested_delay():
    body = {"error": {"code": 429, "details": [{"retryDelay": "17s"}]}}
    p = provider([api_error(429, body), api_error(503), Resp()])
    assert p.generate("q").text == "ok"
    assert p._client.models.calls == 3
    assert p.slept[0] == 18.0
    assert p.slept[1] == 4  # backoff 2**1 * 2


def test_client_errors_are_not_retried():
    p = provider([api_error(400)])
    with pytest.raises(errors.APIError):
        p.generate("q")
    assert p._client.models.calls == 1


def test_gives_up_after_max_retries():
    p = provider([api_error(429)] * 4)
    with pytest.raises(errors.APIError):
        p.generate("q")
    assert p._client.models.calls == 4


class ReadTimeout(Exception):
    pass


def test_transport_timeouts_are_retried_other_exceptions_are_not():
    p = provider([ReadTimeout("stalled"), Resp()])
    assert p.generate("q").text == "ok"
    p = provider([KeyError("bug")])
    with pytest.raises(KeyError):
        p.generate("q")


def test_daily_quota_stops_instead_of_sleeping_for_hours():
    from kzlaw.llm.gemini import QuotaExhausted

    body = {"error": {"code": 429, "details": [{"retryDelay": "61662s"}]}}
    p = provider([api_error(429, body), Resp()])
    with pytest.raises(QuotaExhausted, match="61663s"):
        p.generate("q")
    assert p.slept == []
