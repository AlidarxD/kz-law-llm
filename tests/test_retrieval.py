"""App-side retrieval tests. The retrieval algorithms themselves (BM25, RRF, reranking,
tokenization) are tested in packages/kz-law-retrieval/tests."""

from kz_law_retrieval import Chunk, Hit
from kz_law_retrieval.bm25 import BM25Searcher

from kzlaw.config import Settings
from kzlaw.evaluation.retrieval import Question, dedupe_articles, evaluate, first_gold_rank
from kzlaw.ingest.models import Chunk as AppChunk
from kzlaw.retrieval import build_searcher, retriever_config


def chunk(ngr, art, text, lang="rus", idx=0, title="Закон"):
    return Chunk(
        id=f"{ngr}:{lang}:{art}:{idx}",
        ngr=ngr,
        language=lang,
        law_title=title,
        article_number=art,
        article_title="",
        hierarchy=[],
        chunk_index=idx,
        chunk_count=1,
        url="https://example",
        text=text,
        context_header=f"{title} › Статья {art}",
    )


CHUNKS = [
    chunk("TK", "88", "Ежегодный оплачиваемый трудовой отпуск продолжительностью 24 дня."),
    chunk("TK", "77", "Сверхурочная работа допускается с письменного согласия работника."),
    chunk("NK", "503", "Ставка налога на добавленную стоимость составляет 16 процентов."),
    chunk("TK", "88", "Жыл сайынғы ақы төленетін еңбек демалысы 24 күнтізбелік күн.", "kaz"),
    chunk("TK", "77", "Үстеме жұмыс жұмыскердің жазбаша келісімімен жүргізіледі.", "kaz"),
]


def test_ingestion_writes_the_package_chunk_schema():
    assert AppChunk is Chunk


def test_settings_map_onto_package_config(tmp_path):
    settings = Settings(data_dir=tmp_path, embedding_model="e5-small-int8", rerank_candidates=7)
    config = retriever_config(settings, method="bm25")
    assert config.chunks_dir == tmp_path / "chunks"
    assert config.embedding_model == "e5-small-int8" and config.rerank_candidates == 7
    assert retriever_config(settings, "e5-base-int8").embedding_model == "e5-base-int8"


def test_build_searcher_reads_chunks_from_data_dir(tmp_path):
    (tmp_path / "chunks").mkdir()
    (tmp_path / "chunks" / "TK_rus.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in CHUNKS[:2]), encoding="utf-8"
    )
    searcher = build_searcher("bm25", Settings(data_dir=tmp_path))
    assert searcher.search("сколько дней отпуска", "rus")[0].article_key == ("TK", "88")


def test_article_level_metrics():
    two_chunks = [Hit(chunk("TK", "88", "a", idx=0), 1), Hit(chunk("TK", "88", "b", idx=1), 1)]
    assert dedupe_articles([*two_chunks, Hit(CHUNKS[1], 1)]) == [("TK", "88"), ("TK", "77")]
    assert first_gold_rank([("A", "1"), ("B", "2")], [("B", "2"), ("C", "3")]) == 2
    assert first_gold_rank([("A", "1")], [("B", "2")]) is None

    qs = [
        Question("q1", "rus", "отпуск", [("TK", "88")]),
        Question("q2", "rus", "ставка", [("XX", "1")]),
    ]
    report = evaluate(BM25Searcher(CHUNKS), qs)
    m = report.metrics()
    assert m["hit@1"] == 0.5 and m["hit@10"] == 0.5 and m["mrr@10"] == 0.5
