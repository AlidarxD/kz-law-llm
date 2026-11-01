from kzlaw.ingest.chunker import _windows, chunk_document
from kzlaw.ingest.models import Article, LawDocument
from kzlaw.ingest.parser import parse_document


def test_one_chunk_per_article_and_repealed_skipped(raw_code_rus):
    doc = parse_document(raw_code_rus, "rus")
    chunks = chunk_document(doc)
    assert [c.article_number for c in chunks] == ["1", "2", "4", "18-1", "147"]
    c1 = chunks[0]
    assert c1.id == "K1500000414:rus:1:0"
    assert c1.url == "https://adilet.zan.kz/rus/docs/K1500000414#z1"
    assert c1.context_header.startswith("Трудовой кодекс Республики Казахстан › ОБЩАЯ ЧАСТЬ")
    assert c1.context_header.endswith(
        "Статья 1. Основные понятия, используемые в настоящем Кодексе"
    )
    assert c1.embedding_text.startswith(c1.context_header + "\n")


def test_preamble_is_optional(raw_constitution):
    doc = parse_document(raw_constitution, "rus")
    assert chunk_document(doc)[0].article_number == "1"
    with_preamble = chunk_document(doc, include_preamble=True)
    assert with_preamble[0].article_number == "Преамбула"


def test_long_article_is_split_with_overlap():
    paragraphs = [f"{i}) " + "слово " * 60 for i in range(1, 11)]  # ~370 chars each
    doc = LawDocument(ngr="X", language="rus", title="Закон")
    doc.articles = [Article(number="1", heading="Статья 1. Длинная", paragraphs=paragraphs)]
    chunks = chunk_document(doc, max_chars=1000, overlap=1)
    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)
    assert {c.chunk_count for c in chunks} == {len(chunks)}
    # last paragraph of a chunk starts the next one
    assert chunks[1].text.split("\n")[0] == chunks[0].text.split("\n")[-1]
    # nothing is lost
    joined = "\n".join(c.text for c in chunks)
    assert all(p.strip() in joined for p in paragraphs)


def test_oversized_paragraph_is_hard_split():
    windows = _windows(["а" * 50 + " " + "б" * 2500], max_chars=1000, overlap=1)
    assert all(len(" ".join(w)) <= 1000 for w in windows)
