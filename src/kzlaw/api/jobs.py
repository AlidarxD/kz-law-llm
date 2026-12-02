"""Job queue seen by the API: enqueue a background job, read its state."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from kzlaw.api.schemas import JobResponse

JobKind = Literal["ingest", "build_index"]


class JobQueue(Protocol):
    def enqueue(self, kind: JobKind, **kwargs: Any) -> str: ...

    def status(self, job_id: str) -> JobResponse: ...


class CeleryJobQueue:
    """Jobs on the Celery app in `kzlaw.worker` (imported lazily: the API does not need Celery
    unless job endpoints are enabled)."""

    def __init__(self) -> None:
        from kzlaw import worker

        self._worker = worker
        self._tasks = {"ingest": worker.ingest, "build_index": worker.build_index}

    def enqueue(self, kind: JobKind, **kwargs: Any) -> str:
        return str(self._tasks[kind].apply_async(kwargs=kwargs).id)

    def status(self, job_id: str) -> JobResponse:
        result = self._worker.celery_app.AsyncResult(job_id)
        info = result.info
        if result.state == "SUCCESS":
            return JobResponse(id=job_id, state="SUCCESS", result=result.result)
        if result.state == "FAILURE":
            # Exception type and message only: tracebacks stay in the worker log.
            return JobResponse(id=job_id, state="FAILURE", error=f"{type(info).__name__}: {info}")
        step = info.get("step") if isinstance(info, dict) else None
        return JobResponse(id=job_id, state=result.state, step=step)
