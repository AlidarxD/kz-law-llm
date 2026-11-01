from kzlaw.evaluation.retrieval import Question, dedupe_articles, evaluate, first_gold_rank
from kzlaw.ingest.models import Chunk
from kzlaw.retrieval.bm25 import BM25Searcher
from kzlaw.retrieval.hybrid import HybridSearcher, reciprocal_rank_fusion
from kzlaw.retrieval.text import detect_language, expand_abbreviations, tokenize
from kzlaw.retrieval.types import Hit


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


def test_language_detection():
    assert detect_language("Сколько дней отпуска?") == "rus"
    assert detect_language("Демалыс неше күн?") == "kaz"


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Сколько дней отпуска положено?", "rus") == ["дне", "отпуск", "полож"]
    assert tokenize("отпуска отпуском", "rus") == ["отпуск", "отпуск"]
    # Kazakh: prefix stemming collapses inflected forms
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


def test_rrf_rewards_agreement():
    a, b, c = (Hit(ch, 0) for ch in CHUNKS[:3])
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c], [c, b, a]])
    assert fused[0].chunk.id == b.chunk.id  # ranks 2,1,2 beat 1,2,3 and 3,3,1


class _Fixed:
    def __init__(self, name, hits):
        self.name, self._hits = name, hits

    def search(self, query, language, k=10):
        return self._hits[:k]


def test_hybrid_combines_searchers():
    a, b = Hit(CHUNKS[0], 1), Hit(CHUNKS[1], 1)
    hybrid = HybridSearcher([_Fixed("x", [a, b]), _Fixed("y", [b])])
    assert [h.chunk.id for h in hybrid.search("q", "rus")] == [b.chunk.id, a.chunk.id]
    assert hybrid.name == "hybrid(x+y)"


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
