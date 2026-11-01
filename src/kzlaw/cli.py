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
    from kzlaw.retrieval.chunks import load_chunks
    from kzlaw.retrieval.dense import build_collection, compute_embeddings, make_client
    from kzlaw.retrieval.embeddings import MODELS, Embedder
    from kzlaw.retrieval.factory import collection_name

    settings = get_settings()
    key = model or settings.embedding_model
    chunks = load_chunks(settings.chunks_dir)
    embedder = Embedder(MODELS[key], settings.models_cache_dir, settings.onnx_threads)
    vectors = compute_embeddings(embedder, chunks, settings.data_dir, force=force)
    client = make_client(settings.data_dir, settings.qdrant_url)
    build_collection(client, collection_name(key), chunks, vectors)
    console.print(f"[green]{collection_name(key)}: {len(chunks)} chunks indexed[/green]")


@app.command("search")
def search_cmd(
    query: str,
    method: str = typer.Option("hybrid+rerank", help="bm25 | dense | hybrid, optionally +rerank"),
    model: str = MODEL_OPT,
    k: int = 5,
) -> None:
    """Search the corpus; prints the top articles with links."""
    from kzlaw.retrieval.factory import build_searcher
    from kzlaw.retrieval.text import detect_language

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
    from kzlaw.retrieval.factory import build_searcher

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


if __name__ == "__main__":
    app()
