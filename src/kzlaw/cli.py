from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.table import Table

from kzlaw.config import get_settings
from kzlaw.corpus import load_corpus
from kzlaw.ingest import pipeline

app = typer.Typer(help="KZ Law RAG command line.", no_args_is_help=True)
ingest_app = typer.Typer(help="Download, parse and chunk legal acts.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")

console = Console()


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    from dotenv import load_dotenv

    # API keys (GOOGLE_API_KEY, ANTHROPIC_API_KEY) are read by the SDKs from the environment
    load_dotenv()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@ingest_app.command("download")
def download_cmd(force: bool = typer.Option(False, help="Re-download cached acts")) -> None:
    """Download every act in configs/corpus.yaml (RU + KZ) from adilet.zan.kz."""
    settings = get_settings()
    paths = pipeline.download_all(settings, load_corpus(settings.corpus_file), force=force)
    console.print(f"[green]{len(paths)} files in {settings.raw_dir}[/green]")


@ingest_app.command("process")
def process_cmd() -> None:
    """Parse downloaded acts into articles and write chunks as JSONL."""
    settings = get_settings()
    stats = pipeline.parse_and_chunk_all(settings, load_corpus(settings.corpus_file))
    table = Table("act", "lang", "articles", "repealed", "chunks")
    for s in stats:
        table.add_row(s.ngr, s.language, str(s.articles), str(s.repealed), str(s.chunks))
    table.add_row(
        "total", "", str(sum(s.articles for s in stats)), "", str(sum(s.chunks for s in stats))
    )
    console.print(table)


@ingest_app.command("all")
def all_cmd(force: bool = typer.Option(False, help="Re-download cached acts")) -> None:
    """download + process."""
    download_cmd(force=force)
    process_cmd()


index_app = typer.Typer(help="Build vector indexes.", no_args_is_help=True)
app.add_typer(index_app, name="index")
eval_app = typer.Typer(help="Evaluate retrieval and answers.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")

MODEL_OPT = typer.Option(None, "--model", "-m", help="Embedding model key (default from config)")


@index_app.command("build")
def index_build_cmd(
    model: str = MODEL_OPT,
    force: bool = typer.Option(False, help="Recompute cached embeddings"),
) -> None:
    """Embed all chunks with an ONNX model and load them into Qdrant."""
    name, n = pipeline.build_index(get_settings(), model, force=force)
    console.print(f"[green]{name}: {n} chunks indexed[/green]")


@app.command("search")
def search_cmd(
    query: str,
    method: str = typer.Option("hybrid+rerank", help="bm25 | dense | hybrid, optionally +rerank"),
    model: str = MODEL_OPT,
    k: int = 5,
) -> None:
    """Search the corpus; prints the top articles with links."""
    from kz_law_retrieval import detect_language

    from kzlaw.retrieval import build_searcher

    searcher = build_searcher(method, get_settings(), model)
    for i, hit in enumerate(searcher.search(query, detect_language(query), k), start=1):
        c = hit.chunk
        console.print(f"[bold]{i}. {c.law_title} — {c.context_header.split(' › ')[-1]}[/bold]")
        console.print(f"   {c.url}   [dim]score={hit.score:.3f}[/dim]")
        console.print(f"   {c.text[:300]}…\n")


@eval_app.command("retrieval")
def eval_retrieval_cmd(
    methods: str = typer.Option("bm25", help="Comma-separated, e.g. bm25,dense,hybrid+rerank"),
    model: str = MODEL_OPT,
    questions: str = typer.Option("eval/questions_dev.jsonl", help="JSONL question set"),
    out_dir: str = typer.Option("eval/results", help="Where to write per-method JSON reports"),
) -> None:
    """Article-level hit@k / MRR for each method, overall and per language."""
    import json
    from pathlib import Path

    from kzlaw.evaluation.retrieval import evaluate, load_questions
    from kzlaw.retrieval import build_searcher

    settings = get_settings()
    qs = load_questions(Path(questions))
    table = Table("method", "lang", "hit@1", "hit@3", "hit@5", "hit@10", "MRR@10", "p50 ms")
    for method in [m.strip() for m in methods.split(",") if m.strip()]:
        report = evaluate(build_searcher(method, settings, model), qs)
        name = report.method.replace(":", "_").replace("(", "_").replace(")", "").replace("+", "_")
        out = Path(out_dir) / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
        for lang in (None, "rus", "kaz"):
            m = report.metrics(lang)
            table.add_row(
                report.method if lang is None else "",
                lang or "all",
                *(f"{m[f'hit@{k}']:.2f}" for k in (1, 3, 5, 10)),
                f"{m['mrr@10']:.3f}",
                f"{m['latency_ms_p50']:.0f}",
            )
    console.print(table)


PROVIDER_OPT = typer.Option(
    None, "--provider", "-p", help="gemini | anthropic (default from config)"
)


@app.command("ask")
def ask_cmd(
    question: str,
    method: str = typer.Option("hybrid", help="Retrieval method, see `kzlaw search`"),
    model: str = MODEL_OPT,
    provider: str = PROVIDER_OPT,
    show_sources: bool = typer.Option(False, help="Print the articles given to the model"),
) -> None:
    """Answer a question from the legislation, with citations of articles."""
    from kz_law_retrieval import detect_language

    from kzlaw.generation.answer import build_sources, format_answer, generate_answer
    from kzlaw.llm import get_llm
    from kzlaw.retrieval import build_searcher

    settings = get_settings()
    lang = detect_language(question)
    hits = build_searcher(method, settings, model).search(question, lang, k=30)
    sources = build_sources(hits)
    if show_sources:
        for s in sources:
            console.print(f"[dim][{s.index}] {s.law_title} — {s.heading} {s.url}[/dim]")
    answer = generate_answer(
        question, lang, sources, get_llm(provider, settings), max_tokens=settings.llm_max_tokens
    )
    console.print(format_answer(answer))
    console.print("\n[dim]Не является юридической консультацией / Заң кеңесі емес.[/dim]")


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    workers: int = typer.Option(1, help="Uvicorn worker processes (each loads the models)"),
) -> None:
    """Run the HTTP API and the demo page (http://host:port/, docs at /docs)."""
    import uvicorn

    uvicorn.run(
        "kzlaw.api.app:app_factory",
        factory=True,
        host=host,
        port=port,
        workers=workers,
        proxy_headers=True,
        server_header=False,
    )


@eval_app.command("contexts")
def eval_contexts_cmd(
    method: str = typer.Option("hybrid", help="Retrieval method"),
    model: str = MODEL_OPT,
    questions: str = typer.Option(
        "eval/questions_dev.jsonl,eval/questions_unanswerable.jsonl", help="Comma-separated"
    ),
    out: str = typer.Option("eval/contexts.jsonl", help="Output JSONL"),
) -> None:
    """Retrieve sources for every question once and store them for generation runs."""
    from pathlib import Path

    from kzlaw.evaluation.generation import build_contexts
    from kzlaw.retrieval import build_searcher

    searcher = build_searcher(method, get_settings(), model)
    files = [Path(p.strip()) for p in questions.split(",") if p.strip()]
    records = build_contexts(searcher, files, Path(out))
    found = sum(r.gold_in_sources for r in records if r.answerable)
    total = sum(r.answerable for r in records)
    console.print(
        f"[green]{len(records)} contexts -> {out}; gold article in sources: {found}/{total}[/green]"
    )


@eval_app.command("generation")
def eval_generation_cmd(
    contexts: str = typer.Option("eval/contexts.jsonl", help="From `kzlaw eval contexts`"),
    provider: str = PROVIDER_OPT,
    out: str = typer.Option(
        None, help="Output JSON (default eval/results/generation_<model>.json)"
    ),
    limit: int = typer.Option(0, help="Only the first N questions (0 = all)"),
    pause: float = typer.Option(0.0, help="Seconds between calls (free-tier rate limits)"),
) -> None:
    """Run an LLM on stored contexts; report citation and refusal metrics and cost."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    from kzlaw.evaluation.generation import load_contexts, run_generation, summarize
    from kzlaw.llm import get_llm

    llm = get_llm(provider, get_settings())
    records = load_contexts(Path(contexts))
    if limit:
        records = records[:limit]
    path = Path(out or f"eval/results/generation_{llm.model}.json")
    results = run_generation(
        llm,
        records,
        max_tokens=get_settings().llm_max_tokens,
        pause_s=pause,
        checkpoint=path.with_suffix(".partial.jsonl"),
        progress=lambda msg: console.print(msg, highlight=False, markup=False),
    )
    if len(results) < len(records):
        console.print(
            f"[yellow]{len(records) - len(results)} questions failed; rerun to resume "
            f"from {path.with_suffix('.partial.jsonl')}[/yellow]"
        )
        raise typer.Exit(1)
    summary = summarize(results, llm.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": llm.model,
        "contexts": contexts,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    path.with_suffix(".partial.jsonl").unlink(missing_ok=True)  # complete: no resume needed
    table = Table("metric", "value")
    for k, v in summary.items():
        table.add_row(k, str(v))
    console.print(table)
    console.print(f"[green]{path}[/green]")


@eval_app.command("faithfulness")
def eval_faithfulness_cmd(
    results: str = typer.Argument(..., help="Output of `kzlaw eval generation`"),
    contexts: str = typer.Option("eval/contexts.jsonl", help="Contexts the answers were built on"),
    judge: str = typer.Option("gemini", help="Judge provider: gemini | anthropic"),
    judge_model: str = typer.Option(
        None, help="Judge model (default: KZLAW_GEMINI_MODEL / KZLAW_ANTHROPIC_MODEL)"
    ),
    calibration: int = typer.Option(10, help="Answers re-judged with a planted wrong number"),
    pause: float = typer.Option(0.0, help="Seconds between judge calls (free-tier rate limits)"),
    limit: int = typer.Option(0, help="Only the first N answers (0 = all)"),
    out: str = typer.Option(None, help="Default eval/results/faithfulness_<model>_by_<judge>.json"),
) -> None:
    """LLM-judged faithfulness: is every claim of an answer supported by the cited articles?"""
    import json
    from pathlib import Path

    from kzlaw.evaluation.faithfulness import run_faithfulness, summarize_faithfulness, to_json
    from kzlaw.evaluation.generation import load_contexts
    from kzlaw.llm import get_llm

    payload = json.loads(Path(results).read_text(encoding="utf-8"))
    answers = payload["results"][:limit] if limit else payload["results"]
    by_id = {c.id: c for c in load_contexts(Path(contexts))}
    settings = get_settings()
    if judge_model:
        field = "anthropic_model" if judge == "anthropic" else "gemini_model"
        settings = settings.model_copy(update={field: judge_model})
    llm = get_llm(judge, settings)
    path = Path(out or f"eval/results/faithfulness_{payload['model']}_by_{llm.model}.json")
    judgements = run_faithfulness(
        llm,
        answers,
        by_id,
        calibration=calibration,
        pause_s=pause,
        checkpoint=path.with_suffix(".partial.jsonl"),
        progress=lambda msg: console.print(msg, highlight=False, markup=False),
    )
    summary = summarize_faithfulness(judgements, llm.model)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "answers_from": payload["model"],
        "judge": llm.model,
        "results_file": results,
        "summary": summary,
        "judgements": to_json(judgements),
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if not summary["judge_errors"]:  # keep the checkpoint so a rerun retries failed judgements
        path.with_suffix(".partial.jsonl").unlink(missing_ok=True)
    table = Table("metric", "value")
    for k, v in summary.items():
        table.add_row(k, str(v))
    console.print(table)
    console.print(f"[green]{path}[/green]")


if __name__ == "__main__":
    app()
