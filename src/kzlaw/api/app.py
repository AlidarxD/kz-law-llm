"""HTTP API over the RAG pipeline.

    GET  /v1/search      articles for a query, no LLM
    POST /v1/ask         grounded answer with checked citations
    GET  /v1/articles/{code}/{number}
    GET  /v1/codes       acts in the index
    POST /v1/jobs/ingest, /v1/jobs/index, GET /v1/jobs/{id}   background jobs (admin token)
    GET  /healthz, /readyz, /   liveness, readiness, demo page

Retrieval and the LLM call are blocking (ONNX on CPU, SDK HTTP calls), so they run in worker
threads behind a capacity limiter: a burst of requests queues instead of starving the event
loop or oversubscribing the CPU with parallel cross-encoder passes.
"""

# No `from __future__ import annotations`: FastAPI resolves the route annotations at runtime,
# and some of them close over local settings.
import hmac
import logging
import threading
import time
from collections.abc import Callable
from importlib import resources
from typing import Annotated, Any

import anyio
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from kz_law_retrieval import Article, Retriever, detect_language, normalize_language

from kzlaw import __version__
from kzlaw.api.jobs import CeleryJobQueue, JobQueue
from kzlaw.api.schemas import (
    DISCLAIMER,
    ApiLanguage,
    ArticleRef,
    ArticleResponse,
    AskRequest,
    AskResponse,
    CodeResponse,
    IndexJobRequest,
    IngestJobRequest,
    JobResponse,
    SearchResponse,
    SearchResult,
)
from kzlaw.config import Settings, get_settings
from kzlaw.generation.answer import Source, build_sources, generate_answer
from kzlaw.llm import LLMProvider, get_llm
from kzlaw.retrieval import retriever_config

log = logging.getLogger(__name__)

TO_API: dict[str, ApiLanguage] = {"rus": "ru", "kaz": "kk"}


class IndexNotReady(RuntimeError):
    pass


class Pipeline:
    """Lazily built retriever and LLM shared by all requests."""

    def __init__(
        self,
        settings: Settings,
        retriever_factory: Callable[[], Retriever] | None = None,
        llm_factory: Callable[[], LLMProvider] | None = None,
    ) -> None:
        self.settings = settings
        self._retriever_factory = retriever_factory or self._default_retriever
        self._llm_factory = llm_factory or (lambda: get_llm(settings=settings))
        self._retriever: Retriever | None = None
        self._llm: LLMProvider | None = None
        self._lock = threading.Lock()
        self.limiter = anyio.CapacityLimiter(settings.api_max_concurrency)

    def _default_retriever(self) -> Retriever:
        chunks = self.settings.chunks_dir
        if not chunks.is_dir() or not any(chunks.glob("*.jsonl")):
            raise IndexNotReady(f"no chunks in {chunks}; run `kzlaw ingest all`")
        return Retriever.from_config(
            retriever_config(self.settings, method=self.settings.api_method)
        )

    @property
    def retriever(self) -> Retriever:
        with self._lock:
            if self._retriever is None:
                self._retriever = self._retriever_factory()
            return self._retriever

    @property
    def llm(self) -> LLMProvider:
        with self._lock:
            if self._llm is None:
                self._llm = self._llm_factory()
            return self._llm

    async def run(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await anyio.to_thread.run_sync(fn, *args, limiter=self.limiter)


def _ref(s: Source) -> ArticleRef:
    return ArticleRef(
        index=s.index,
        code=s.ngr,
        number=s.article_number,
        law_title=s.law_title,
        heading=s.heading,
        url=s.url,
    )


def _snippet(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def _language(text: str, given: str | None) -> str:
    return normalize_language(given) if given else detect_language(text)


def create_app(
    settings: Settings | None = None,
    pipeline: Pipeline | None = None,
    jobs: JobQueue | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    pipe = pipeline or Pipeline(settings)
    admin_token = settings.api_admin_token.get_secret_value() if settings.api_admin_token else None
    job_queue: JobQueue | None = jobs
    if admin_token and job_queue is None:
        job_queue = CeleryJobQueue()

    app = FastAPI(
        title="KZ Law RAG",
        version=__version__,
        description="Grounded question answering over the legislation of Kazakhstan (RU/KZ). "
        "Answers cite articles of the current text; not legal advice.",
    )
    if settings.api_cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api_cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type", "authorization"],
        )

    @app.exception_handler(IndexNotReady)
    async def not_ready(_request: Request, exc: IndexNotReady) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)

    def require_admin(request: Request) -> None:
        if admin_token is None or job_queue is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND)
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.encode(), admin_token.encode()
        ):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, headers={"WWW-Authenticate": "Bearer"}
            )

    Admin = Annotated[None, Depends(require_admin)]

    # ---- service -----------------------------------------------------------------------

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        try:
            codes = await pipe.run(lambda: pipe.retriever.codes())
        except IndexNotReady as exc:
            return JSONResponse({"status": "not ready", "detail": str(exc)}, status_code=503)
        return JSONResponse({"status": "ready", "acts": len(codes)})

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    async def demo() -> str:
        return resources.files("kzlaw.api").joinpath("static/index.html").read_text("utf-8")

    # ---- retrieval -----------------------------------------------------------------------

    @app.get("/v1/search", response_model=SearchResponse)
    async def search(
        q: Annotated[str, Query(min_length=2, max_length=settings.api_max_question_chars)],
        lang: ApiLanguage | None = None,
        code: str | None = None,
        k: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> SearchResponse:
        language = _language(q, lang)
        articles: list[Article] = await pipe.run(
            lambda: pipe.retriever.search(q, language, code=code, top_k=k)
        )
        return SearchResponse(
            query=q,
            language=TO_API[language],
            method=settings.api_method,
            results=[
                SearchResult(
                    code=a.code,
                    number=a.number,
                    law_title=a.law_title,
                    heading=a.heading,
                    url=a.url,
                    score=a.score,
                    snippet=_snippet(a.text),
                )
                for a in articles
            ],
        )

    @app.get("/v1/articles/{code}/{number}", response_model=ArticleResponse)
    async def article(code: str, number: str, lang: ApiLanguage = "ru") -> ArticleResponse:
        found = await pipe.run(lambda: pipe.retriever.get_article(code, number, lang))
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"article {number} of {code} not found")
        return ArticleResponse(
            code=found.code,
            number=found.number,
            language=TO_API[found.language],
            law_title=found.law_title,
            heading=found.heading,
            hierarchy=found.hierarchy,
            url=found.url,
            text=found.text,
        )

    @app.get("/v1/codes", response_model=list[CodeResponse])
    async def codes() -> list[CodeResponse]:
        infos = await pipe.run(lambda: pipe.retriever.codes())
        return [
            CodeResponse(
                code=c.code, language=TO_API[c.language], title=c.title, articles=c.articles
            )
            for c in infos
        ]

    # ---- generation ----------------------------------------------------------------------

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(body: AskRequest) -> AskResponse:
        question = body.question.strip()
        if len(question) > settings.api_max_question_chars:
            raise HTTPException(
                422,
                f"question is longer than {settings.api_max_question_chars} characters",
            )
        language = _language(question, body.language)
        started = time.perf_counter()
        hits = await pipe.run(
            lambda: pipe.retriever.search_hits(question, language, body.code, k=30)
        )
        sources = build_sources(hits)
        try:
            llm = await pipe.run(lambda: pipe.llm)
        except Exception as exc:  # missing SDK or API key
            log.error("LLM unavailable: %s", exc)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "LLM is not configured"
            ) from exc
        try:
            answer = await pipe.run(
                lambda: generate_answer(
                    question,
                    language,
                    sources,
                    llm,
                    temperature=settings.llm_temperature,
                    max_tokens=settings.llm_max_tokens,
                )
            )
        except Exception as exc:
            log.exception("LLM call failed")
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM provider error") from exc
        api_lang = TO_API[language]
        return AskResponse(
            question=question,
            language=api_lang,
            answer=answer.text,
            refused=answer.refused,
            citations=[_ref(s) for s in answer.cited_sources],
            sources=[_ref(s) for s in sources],
            invalid_citations=answer.invalid_citations,
            truncated=answer.truncated,
            model=answer.llm.model if answer.llm else None,
            latency_ms=round((time.perf_counter() - started) * 1000),
            disclaimer=DISCLAIMER[api_lang],
        )

    # ---- background jobs -------------------------------------------------------------------

    @app.post("/v1/jobs/ingest", response_model=JobResponse, status_code=202)
    async def enqueue_ingest(_: Admin, body: IngestJobRequest | None = None) -> JobResponse:
        assert job_queue is not None
        job_id = job_queue.enqueue("ingest", force=(body or IngestJobRequest()).force)
        return JobResponse(id=job_id, state="PENDING")

    @app.post("/v1/jobs/index", response_model=JobResponse, status_code=202)
    async def enqueue_index(_: Admin, body: IndexJobRequest | None = None) -> JobResponse:
        assert job_queue is not None
        req = body or IndexJobRequest()
        job_id = job_queue.enqueue("build_index", model=req.model, force=req.force)
        return JobResponse(id=job_id, state="PENDING")

    @app.get("/v1/jobs/{job_id}", response_model=JobResponse)
    async def job_status(_: Admin, job_id: str) -> JobResponse:
        assert job_queue is not None
        return await anyio.to_thread.run_sync(job_queue.status, job_id)

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn --factory kzlaw.api.app:app_factory`."""
    return create_app()
