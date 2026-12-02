"""Background jobs: re-ingesting the corpus and rebuilding the vector index.

Both take minutes (download ~2 min, embedding ~50 min on 2 cores), so the API only enqueues
them and returns a job id. Run a worker with:

    celery -A kzlaw.worker worker --concurrency 1 --loglevel INFO

One job of a kind runs at a time (a Redis lock), because two ingestions would write the same
files and two index builds would rebuild the same Qdrant collection.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any

from celery import Celery, Task

from kzlaw.config import get_settings
from kzlaw.corpus import load_corpus
from kzlaw.ingest import pipeline

log = logging.getLogger(__name__)

LOCK_TTL_S = 3 * 3600


def make_celery(broker_url: str | None = None) -> Celery:
    url = broker_url or get_settings().redis_url
    app = Celery("kzlaw", broker=url, backend=url)
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        task_acks_late=True,  # a crashed worker's job is redelivered
        worker_prefetch_multiplier=1,  # long jobs: do not reserve the next one
        result_expires=7 * 86400,
        broker_connection_retry_on_startup=True,
    )
    return app


celery_app = make_celery()


class JobAlreadyRunning(RuntimeError):
    pass


@contextmanager
def single_flight(app: Celery, name: str, job_id: str) -> Iterator[None]:
    """Hold a Redis lock for the duration of a job; skip when it is taken. In eager mode (tests)
    there is no Redis and the lock is skipped."""
    if app.conf.task_always_eager:
        yield
        return
    client = app.backend.client  # type: ignore[attr-defined]
    key = f"kzlaw:lock:{name}"
    if not client.set(key, job_id, nx=True, ex=LOCK_TTL_S):
        raise JobAlreadyRunning(f"{name} is already running ({client.get(key)!r})")
    try:
        yield
    finally:
        if client.get(key) in (job_id, job_id.encode()):
            client.delete(key)


def _progress(task: Task, step: str) -> Callable[[], None]:
    def update() -> None:
        if task.request.id and not task.request.is_eager:
            task.update_state(state="PROGRESS", meta={"step": step})

    return update


@celery_app.task(bind=True, name="kzlaw.ingest")
def ingest(self: Task, force: bool = False) -> dict[str, Any]:
    """Download the acts in configs/corpus.yaml from Adilet, parse and chunk them."""
    settings = get_settings()
    corpus = load_corpus(settings.corpus_file)
    with single_flight(self.app, "ingest", self.request.id or "eager"):
        _progress(self, "download")()
        files = pipeline.download_all(settings, corpus, force=force)
        _progress(self, "parse")()
        stats = pipeline.parse_and_chunk_all(settings, corpus)
    return {
        "files": len(files),
        "articles": sum(s.articles for s in stats),
        "chunks": sum(s.chunks for s in stats),
        "acts": [asdict(s) for s in stats],
    }


@celery_app.task(bind=True, name="kzlaw.build_index")
def build_index(self: Task, model: str | None = None, force: bool = False) -> dict[str, Any]:
    """Embed the chunks and (re)build the Qdrant collection for one embedding model."""
    settings = get_settings()
    with single_flight(self.app, "build_index", self.request.id or "eager"):
        _progress(self, "embed")()
        collection, chunks = pipeline.build_index(settings, model, force=force)
    return {"collection": collection, "chunks": chunks}
