"""Celery jobs in eager mode, with the slow pipeline steps replaced."""

import fakeredis
import pytest

from kzlaw import worker
from kzlaw.api.jobs import CeleryJobQueue
from kzlaw.ingest.pipeline import DocStats


@pytest.fixture
def eager():
    conf = worker.celery_app.conf
    old = conf.task_always_eager, conf.task_eager_propagates
    conf.task_always_eager, conf.task_eager_propagates = True, True
    yield
    conf.task_always_eager, conf.task_eager_propagates = old


def test_ingest_downloads_then_parses(eager, monkeypatch):
    calls = []
    monkeypatch.setattr(
        worker.pipeline,
        "download_all",
        lambda s, c, force=False: calls.append(("download", force)) or ["a", "b"],
    )
    monkeypatch.setattr(
        worker.pipeline,
        "parse_and_chunk_all",
        lambda s, c: calls.append(("parse",)) or [DocStats("K1", "rus", 10, 1, 12)],
    )
    result = worker.ingest.delay(force=True).get()
    assert calls == [("download", True), ("parse",)]
    assert result["files"] == 2
    assert result["articles"] == 10
    assert result["chunks"] == 12
    assert result["acts"][0]["ngr"] == "K1"


def test_build_index_passes_model_and_force(eager, monkeypatch):
    monkeypatch.setattr(
        worker.pipeline, "build_index", lambda s, model=None, force=False: (f"chunks_{model}", 7)
    )
    assert worker.build_index.delay(model="e5", force=True).get() == {
        "collection": "chunks_e5",
        "chunks": 7,
    }


def test_job_failure_propagates(eager, monkeypatch):
    def boom(*a, **k):
        raise ValueError("Unknown embedding model 'x'")

    monkeypatch.setattr(worker.pipeline, "build_index", boom)
    with pytest.raises(ValueError, match="Unknown embedding model"):
        worker.build_index.delay(model="x").get()


class FakeBackend:
    def __init__(self):
        self.client = fakeredis.FakeRedis()


class FakeApp:
    def __init__(self):
        self.conf = type("Conf", (), {"task_always_eager": False})()
        self.backend = FakeBackend()


def test_single_flight_blocks_a_second_job_and_releases_the_lock():
    app = FakeApp()
    with worker.single_flight(app, "ingest", "job-1"):
        with (
            pytest.raises(worker.JobAlreadyRunning, match="job-1"),
            worker.single_flight(app, "ingest", "job-2"),
        ):
            pass
        with worker.single_flight(app, "build_index", "job-3"):  # other kind: allowed
            pass
    assert app.backend.client.get("kzlaw:lock:ingest") is None
    with worker.single_flight(app, "ingest", "job-4"):
        pass


def test_single_flight_does_not_release_a_lock_it_does_not_own():
    app = FakeApp()
    with worker.single_flight(app, "ingest", "job-1"):
        app.backend.client.set("kzlaw:lock:ingest", "job-9")  # lock expired and was retaken
    assert app.backend.client.get("kzlaw:lock:ingest") == b"job-9"


def test_job_queue_reports_states(monkeypatch):
    class Result:
        def __init__(self, state, info=None, result=None):
            self.state, self.info, self.result = state, info, result

    results = {
        "ok": Result("SUCCESS", result={"chunks": 3}),
        "bad": Result("FAILURE", info=ValueError("no chunks")),
        "run": Result("PROGRESS", info={"step": "embed"}),
        "new": Result("PENDING"),
    }
    monkeypatch.setattr(worker.celery_app, "AsyncResult", lambda job_id: results[job_id])
    queue = CeleryJobQueue()
    assert queue.status("ok").result == {"chunks": 3}
    assert queue.status("bad").error == "ValueError: no chunks"
    assert queue.status("run").step == "embed"
    assert queue.status("new").state == "PENDING"
