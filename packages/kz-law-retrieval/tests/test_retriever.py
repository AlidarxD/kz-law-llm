from pathlib import Path

import pytest
from kz_law_retrieval import (
    Chunk,
    Retriever,
    RetrieverConfig,
    merge_chunk_texts,
    normalize_language,
)
from kz_law_retrieval.bm25 import BM25Searcher
from kz_law_retrieval.hybrid import HybridSearcher, reciprocal_rank_fusion
from kz_law_retrieval.text import detect_language, expand_abbreviations, tokenize
from kz_law_retrieval.types import Hit


def chunk(ngr, art, text, lang="rus", idx=0, count=1, title="Закон"):
    return Chunk(
        id=f"{ngr}:{lang}:{art}:{idx}",
        ngr=ngr,
        language=lang,
        law_title=title,
        article_number=art,
        article_title="",
        hierarchy=[],
        chunk_index=idx,
        chunk_count=count,
        url=f"https://adilet.zan.kz/{lang}/docs/{ngr}",
        text=text,
        context_header=f"{title} › Статья {art}",
    )


CHUNKS = [
    chunk("TK", "88", "Ежегодный оплачиваемый трудовой отпуск продолжительностью 24 дня."),
    chunk("TK", "77", "Сверхурочная работа допускается с письменного согласия работника."),
    chunk("NK", "503", "Ставка налога на добавленную стоимость составляет 16 процентов."),
    chunk(
        "NK",
        "504",
        "Отпуск товаров со склада покупателю облагается налогом на добавленную стоимость "
        "в общем порядке, установленном настоящим Кодексом для реализации товаров.",
    ),
    chunk("TK", "88", "Жыл сайынғы ақы төленетін еңбек демалысы 24 күнтізбелік күн.", "kaz"),
    chunk("TK", "77", "Үстеме жұмыс жұмыскердің жазбаша келісімімен жүргізіледі.", "kaz"),
]


def test_language_detection_and_aliases():
    assert detect_language("Сколько дней отпуска?") == "rus"
    assert detect_language("Демалыс неше күн?") == "kaz"
    assert normalize_language("ru") == "rus" and normalize_language("kk") == "kaz"
    assert normalize_language("KAZ") == "kaz"
    with pytest.raises(ValueError):
        normalize_language("en")


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Сколько дней отпуска положено?", "rus") == ["дне", "отпуск", "полож"]
    assert tokenize("отпуска отпуском", "rus") == ["отпуск", "отпуск"]
    assert tokenize("демалысы демалысының", "kaz") == ["демалы", "демалы"]


def test_abbreviation_expansion():
    assert "добавленную" in expand_abbreviations("ставка НДС", "rus")
    assert expand_abbreviations("обычный вопрос", "rus") == "обычный вопрос"


def test_bm25_ranks_relevant_chunk_first_and_respects_language():
    bm25 = BM25Searcher(CHUNKS)
    assert bm25.search("сколько дней отпуска", "rus")[0].article_key == ("TK", "88")
    assert bm25.search("ставка НДС", "rus")[0].article_key == ("NK", "503")
    kz = bm25.search("еңбек демалысы", "kaz")
    assert kz[0].article_key == ("TK", "88")
    assert all(h.chunk.language == "kaz" for h in kz)
    assert bm25.search("абракадабра", "rus") == []


def test_bm25_code_filter():
    bm25 = BM25Searcher(CHUNKS)
    unfiltered = {h.chunk.ngr for h in bm25.search("отпуск", "rus")}
    assert unfiltered == {"TK", "NK"}
    assert {h.chunk.ngr for h in bm25.search("отпуск", "rus", code="NK")} == {"NK"}
    assert bm25.search("отпуск", "rus", code="MISSING") == []


def test_rrf_rewards_agreement():
    a, b, c = (Hit(ch, 0) for ch in CHUNKS[:3])
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c], [c, b, a]])
    assert fused[0].chunk.id == b.chunk.id  # ranks 2,1,2 beat 1,2,3 and 3,3,1


class _Fixed:
    def __init__(self, name, hits):
        self.name, self._hits = name, hits
        self.codes = []

    def search(self, query, language, k=10, code=None):
        self.codes.append(code)
        return self._hits[:k]


def test_hybrid_combines_searchers_and_passes_code():
    a, b = Hit(CHUNKS[0], 1), Hit(CHUNKS[1], 1)
    x, y = _Fixed("x", [a, b]), _Fixed("y", [b])
    hybrid = HybridSearcher([x, y])
    assert [h.chunk.id for h in hybrid.search("q", "rus")] == [b.chunk.id, a.chunk.id]
    assert hybrid.name == "hybrid(x+y)"
    hybrid.search("q", "rus", code="TK")
    assert x.codes == [None, "TK"] and y.codes == [None, "TK"]


def test_merge_chunk_texts_drops_overlap():
    parts = [
        chunk("NK", "1", "p1\np2\np3", idx=0, count=3),
        chunk("NK", "1", "p3\np4", idx=1, count=3),
        chunk("NK", "1", "p4\np5", idx=2, count=3),
    ]
    assert merge_chunk_texts(list(reversed(parts))) == "p1\np2\np3\np4\np5"
    # non-consecutive chunks (a search hit subset) are simply joined
    assert merge_chunk_texts([parts[0], parts[2]]) == "p1\np2\np3\np4\np5"


def test_retriever_search_groups_chunks_into_articles():
    long = [
        chunk("TK", "88", "Ежегодный отпуск 24 дня.\nОтпуск предоставляется.", idx=0, count=2),
        chunk("TK", "88", "Отпуск предоставляется.\nОтпуск переносится.", idx=1, count=2),
        *CHUNKS[1:],
    ]
    retriever = Retriever(long, lambda: BM25Searcher(long))
    results = retriever.search("отпуск", "ru", top_k=5)
    keys = [(a.code, a.number) for a in results]
    assert len(keys) == len(set(keys))
    assert ("TK", "88") in keys
    tk88 = next(a for a in results if a.number == "88")
    assert tk88.text.count("Отпуск предоставляется.") == 1
    assert tk88.score is not None and tk88.key == "TK:rus:88"
    assert len(retriever.search("отпуск", "ru", top_k=1)) == 1
    assert [a.code for a in retriever.search("отпуск", "ru", code="NK")] == ["NK"]
    assert retriever.search("   ", "ru") == []
    with pytest.raises(ValueError):
        retriever.search("отпуск", "ru", top_k=0)


def test_get_article_and_codes_do_not_build_the_searcher():
    def boom():
        raise AssertionError("searcher must not be built")

    retriever = Retriever(CHUNKS, boom)
    article = retriever.get_article("TK", "88", "kk")
    assert article is not None and article.language == "kaz" and "24" in article.text
    assert article.heading == "Статья 88" and article.score is None
    assert retriever.get_article("TK", "999", "ru") is None
    codes = {(c.code, c.language): c.articles for c in retriever.codes()}
    assert codes == {("NK", "rus"): 2, ("TK", "kaz"): 2, ("TK", "rus"): 2}
    assert [a.number for a in retriever.articles("TK", "ru")] == ["88", "77"]


def test_from_config_reads_chunk_files(tmp_path: Path):
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    (chunks_dir / "TK_rus.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in CHUNKS if c.language == "rus"), encoding="utf-8"
    )
    retriever = Retriever.from_config(RetrieverConfig(data_dir=tmp_path, method="bm25"))
    assert retriever.search("сколько дней отпуска", "ru")[0].number == "88"
    with pytest.raises(FileNotFoundError):
        Retriever.from_config(RetrieverConfig(data_dir=tmp_path / "missing"))
