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


if __name__ == "__main__":
    app()
