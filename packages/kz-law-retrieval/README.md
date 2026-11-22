# kz-law-retrieval

Retrieval layer of [kz-law-llm](../../README.md), packaged for reuse: hybrid search over the
legislation of Kazakhstan in Russian and Kazakh.

- **BM25** (Lucene IDF) on a sparse matrix, Snowball stemming for Russian, prefix stemming for Kazakh
- **multilingual-e5** embeddings through ONNX Runtime (INT8), served from Qdrant
- **Reciprocal rank fusion** of both rankings
- **bge-reranker-v2-m3** cross-encoder (INT8 ONNX) on the top candidates

## Install

```bash
pip install "kz-law-retrieval[dense] @ git+https://github.com/AlidarXD/kz-law-llm#subdirectory=packages/kz-law-retrieval"
```

Without the `dense` extra only `method="bm25"` is available (no ONNX Runtime, no Qdrant).

## Usage

The index (`data/chunks/*.jsonl` and `data/qdrant/`) is built by kz-law-llm:
`kzlaw ingest all && kzlaw index build -m e5-base-int8`.

```python
from pathlib import Path
from kz_law_retrieval import Retriever, RetrieverConfig

retriever = Retriever.from_config(RetrieverConfig(data_dir=Path("data")))

for article in retriever.search("Сколько дней отпуска положено?", lang="ru", top_k=5):
    print(article.code, article.number, article.heading, article.url, article.score)

# restrict to one act (Adilet code)
retriever.search("сверхурочная работа", lang="ru", code="K1500000414")

# full text of one article; None if it is not indexed
article = retriever.get_article("K1500000414", "88", lang="ru")
```

`lang` accepts `ru`/`kk` or the corpus codes `rus`/`kaz`. Methods: `bm25`, `dense`, `hybrid`,
each optionally `+rerank` (default `hybrid+rerank`).
