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

Result of `kzlaw ingest all` (November 2026 editions):

| Act | Articles (RU / KZ) | Repealed, not indexed (RU / KZ) | Chunks (RU / KZ) |
|---|---|---|---|
| Constitution | 96 / 96 | 0 / 0 | 108 / 107 |
| Civil Code, General part | 425 / 425 | 9 / 7 | 455 / 452 |
| Civil Code, Special part | 744 / 742 | 4 / 4 | 790 / 784 |
| Labour Code | 227 / 227 | 3 / 3 | 333 / 328 |
| Administrative Offences | 1079 / 1079 | 58 / 55 | 1413 / 1378 |
| Criminal Code | 504 / 504 | 13 / 13 | 609 / 598 |
| Tax Code | 848 / 848 | 0 / 0 | 1810 / 1789 |
| **Total** | **7844** | | **10954** |

Article numbering has no gaps in any act in either language; median chunk is ~1.1k characters.

### Data quality notes

Validating the parser on the full corpus surfaced quirks of the source that the parser now
handles (each one is covered by a test):

- **Repeal recorded only in a footnote.** Many repealed articles keep their heading and have
  no text — only "Сноска. Статья 108 исключена Законом РК…". They are detected and excluded,
  otherwise the model could cite a norm that no longer exists.
- **Latin letters inside Cyrillic headings.** Two articles of the Russian Code of Administrative
  Offences are headed "Cтатья" with a Latin *C* and were silently lost; keyword matching now
  folds Latin look-alike letters.
- **Chapter and article in one heading**, separated by a plain newline instead of `<br>`.
- **Kazakh headings without "бап"** ("54-1. Сырттай байқау", "810-812.") for repealed articles;
  accepted only when the number continues the previous article's numbering.
- **Misspelt publisher notes** ("ЗҚАИ-ның ескертрпесі!") together with the paragraph they
  annotate, which describes a *future* edition of the article — both are dropped.
- **RU and KZ editions are not always in sync.** Article 434-3 of the Code of Administrative
  Offences (added 30.12.2025) exists only in the Russian edition and article 889-1
  (added 01.07.2026) only in the Kazakh one. The corpus keeps each edition as published.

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
pip install -e ".[dev,dense,llm]"
cp .env.example .env          # add GOOGLE_API_KEY and/or ANTHROPIC_API_KEY

kzlaw ingest all              # download + parse + chunk; prints a per-act summary
kzlaw index build -m e5-large # embed chunks (ONNX) and load them into Qdrant
kzlaw search "Сколько дней отпуска положено работнику?"
kzlaw eval retrieval --methods bm25,dense,hybrid,hybrid+rerank
pytest
```

## Retrieval

| Component | Choice | Why |
|---|---|---|
| Lexical | BM25 on a sparse matrix, one index per language | exact legal terms, article numbers |
| Russian tokens | Snowball stemmer + stop words | inflection |
| Kazakh tokens | 6-character prefix + stop words | agglutinative, no Snowball stemmer |
| Abbreviations | НДС, ИПН, КоАП, ҚҚС, ЖТС … expanded in queries | the acts spell them out |
| Dense | multilingual embeddings via ONNX Runtime (fastembed), Qdrant | paraphrased, everyday questions |
| Fusion | reciprocal rank fusion (k = 60) | score scales of BM25 and cosine are incomparable |
| Reranking | `bge-reranker-v2-m3`, INT8 ONNX | cross-encoder precision at CPU cost |

Models are run through ONNX Runtime rather than PyTorch so the whole pipeline works on a
2-core CPU box; prompt templates (`query:` / `passage:`, instructions) are set per model in
`retrieval/embeddings.py`.

### Dev set and first results

`eval/questions_dev.jsonl` — 54 questions (37 RU, 17 KZ) written the way people actually ask
("можно ли пить пиво в парке?", "одалживаю деньги другу — нужно ли письменно?"), each with gold
articles checked against the corpus. Metrics are article-level: chunks of one article count once.

| Method | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.35 | 0.65 | 0.72 | 0.477 |
| Dense / hybrid / + rerank | *pending* | | | |

BM25 misses exactly where wording differs from the law: "переработки" vs "сверхурочная работа",
"в нетрезвом виде" vs "в состоянии опьянения", "за свой счёт" vs "без сохранения заработной платы".
That gap is what the dense and hybrid runs are meant to close.

## Project layout

```
configs/corpus.yaml        acts to ingest
src/kzlaw/
  config.py                settings (env / .env, prefix KZLAW_)
  ingest/                  adilet client, parser, chunker, pipeline
  retrieval/               BM25, ONNX embeddings + Qdrant, RRF hybrid, reranker
  evaluation/              article-level hit@k / MRR
  llm/                     provider-agnostic LLM interface: Gemini, Claude
  cli.py                   `kzlaw` command
eval/questions_dev.jsonl   dev question set with gold articles
tests/                     parser, chunker and retrieval tests
```

The LLM layer is provider-agnostic: `KZLAW_LLM_PROVIDER=gemini|anthropic` switches the model
without touching the pipeline, which is what the model comparison in stage 4 relies on.

## Roadmap

- [x] **1. Ingestion** — Adilet client, structural parser (RU/KZ), article-level chunking, CLI, tests, CI
- [ ] **2. Retrieval** — *in progress*: BM25, dev set and metrics done; ONNX embeddings in Qdrant,
  RRF hybrid and INT8 reranker implemented, model comparison pending
- [ ] **3. Generation** — answers only from retrieved articles, inline citations with links,
  explicit refusal when the sources don't contain the answer, RU/KZ answers
- [ ] **4. Evaluation** — 100+ question set with gold articles; recall@k, MRR, faithfulness,
  answer relevance; embedding-model and LLM (Gemini vs Claude) comparison tables
- [ ] **5. Serving** — FastAPI API, Celery + Redis ingestion jobs, Docker Compose, web UI demo
