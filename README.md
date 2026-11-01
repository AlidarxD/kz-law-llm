# KZ Law RAG

Question answering over the legislation of the Republic of Kazakhstan in **Russian and Kazakh**,
with every answer grounded in and cited to a specific article of a specific act.

> Status: **work in progress** — stage 1 of 5 (ingestion) is done. See [Roadmap](#roadmap).
> Not legal advice.

## Why

General-purpose LLMs answer questions about Kazakhstan law from memory: they mix up repealed
and current editions, invent article numbers and are weak in Kazakh. This project retrieves
the current text of the act from the official source and makes the model answer only from it,
with a link to the exact article — and says "not found in the sources" when it isn't there.

## Corpus

Source: [adilet.zan.kz](https://adilet.zan.kz), the official legal information system.
The current edition of each act is downloaded in both languages (`configs/corpus.yaml`):

| Act | Adilet code |
|---|---|
| Constitution (adopted at the referendum of 15.03.2026, in force since 01.07.2026) | `K2600000000` |
| Civil Code — General part / Special part | `K940001000_` / `K990000409_` |
| Labour Code | `K1500000414` |
| Code of Administrative Offences | `K1400000235` |
| Criminal Code | `K1400000226` |
| Tax Code (in force since 01.01.2026) | `K2500000214` |

## How ingestion works

```
adilet JSON API ──► raw/*.json ──► parser ──► parsed/*.json ──► chunker ──► chunks/*.jsonl
  /api/documents/       cache        HTML → hierarchy           article-level chunks
  by-ngr/<code>                      + articles                 + context header + URL
```

- **Fetching.** The site is a single-page app; its document page calls
  `GET /api/documents/by-ngr/<code>?language=rus|kaz`, which returns metadata and the full
  HTML text. Requests are throttled, retried with exponential backoff and cached on disk.
- **Parsing.** The HTML is flattened into heading/body lines and rebuilt into
  `Part › Section › Chapter › Paragraph › Article`. It handles both heading layouts used on
  Adilet (`<p><b>Статья N.</b></p>` and `<h3>Статья N</h3>`), untitled constitutional articles,
  Kazakh numbering (`N-бап`, `N-тарау`, `N-бөлім`), sections whose title is a separate heading,
  and tables.
- **Cleaning.** Amendment notes (`<span class="note">`, "Сноска." / "Ескерту.") are moved out of
  the article text into `amendments`, publisher notes ("Примечание ИЗПИ!") are dropped, and
  repealed articles ("Исключена…", "Алып тасталды…") are flagged and not indexed.
- **Chunking.** One article = one chunk whenever it fits, because the article is the unit a
  lawyer cites. Long articles (definitions, rates) are split on paragraph boundaries with a
  one-paragraph overlap. Each chunk is embedded together with a context header
  (`Act › Chapter › Article N. Title`) so that a fragment like "2) …" is still retrievable,
  and carries a deep link such as `https://adilet.zan.kz/rus/docs/K1500000414#z1`.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,llm]"
cp .env.example .env          # add GOOGLE_API_KEY and/or ANTHROPIC_API_KEY

kzlaw ingest all              # download + parse + chunk; prints a per-act summary
pytest
```

## Project layout

```
configs/corpus.yaml        acts to ingest
src/kzlaw/
  config.py                settings (env / .env, prefix KZLAW_)
  ingest/                  adilet client, parser, chunker, pipeline
  llm/                     provider-agnostic LLM interface: Gemini, Claude
  cli.py                   `kzlaw` command
tests/                     parser and chunker tests on fixtures mirroring Adilet markup
```

The LLM layer is provider-agnostic: `KZLAW_LLM_PROVIDER=gemini|anthropic` switches the model
without touching the pipeline, which is what the model comparison in stage 4 relies on.

## Roadmap

- [x] **1. Ingestion** — Adilet client, structural parser (RU/KZ), article-level chunking, CLI, tests, CI
- [ ] **2. Retrieval** — multilingual embeddings (bge-m3, multilingual-e5, …) in Qdrant, BM25 + dense
  hybrid search, cross-encoder reranking
- [ ] **3. Generation** — answers only from retrieved articles, inline citations with links,
  explicit refusal when the sources don't contain the answer, RU/KZ answers
- [ ] **4. Evaluation** — 100+ question set with gold articles; recall@k, MRR, faithfulness,
  answer relevance; embedding-model and LLM (Gemini vs Claude) comparison tables
- [ ] **5. Serving** — FastAPI API, Celery + Redis ingestion jobs, Docker Compose, web UI demo
