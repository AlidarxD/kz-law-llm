# KZ Law RAG

Question answering over the legislation of the Republic of Kazakhstan in **Russian and Kazakh**,
with every answer grounded in and cited to a specific article of a specific act.

> Status: **work in progress** — ingestion and retrieval are done, generation is implemented.
> See [Roadmap](#roadmap).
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
kzlaw index build -m e5-base-int8   # embed chunks (ONNX INT8) and load them into Qdrant
kzlaw search "Сколько дней отпуска положено работнику?" -m e5-base-int8
kzlaw ask "Можно ли пить пиво в парке?" -m e5-base-int8 -p anthropic
kzlaw eval retrieval -m e5-base-int8 --methods bm25,dense,hybrid,hybrid+rerank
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

### Dev set

`eval/questions_dev.jsonl` — 54 questions (37 RU, 17 KZ) written the way people actually ask
("можно ли пить пиво в парке?", "одалживаю деньги другу — нужно ли письменно?"), each with gold
articles checked against the corpus. Metrics are article-level: chunks of one article count once.

### Results

All runs on a 2-core CPU without GPU; latency is per query.

| Method | hit@1 | hit@5 | hit@10 | MRR@10 | hit@5 RU | hit@5 KZ | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 | 0.35 | 0.65 | 0.72 | 0.477 | 0.57 | 0.82 | <1 ms |
| dense: potion-multilingual-128M | 0.13 | 0.31 | 0.54 | 0.233 | 0.32 | 0.29 | 126 ms |
| dense: multilingual-e5-small INT8 | 0.44 | 0.69 | 0.80 | 0.551 | 0.65 | 0.76 | 116 ms |
| dense: multilingual-e5-base INT8 | 0.48 | 0.74 | 0.81 | 0.582 | 0.76 | 0.71 | 151 ms |
| hybrid: BM25 + potion | 0.24 | 0.48 | 0.74 | 0.372 | 0.38 | 0.71 | 106 ms |
| hybrid: BM25 + e5-small INT8 | 0.44 | 0.76 | 0.81 | 0.573 | 0.68 | 0.94 | 119 ms |
| hybrid: BM25 + e5-base INT8 | 0.52 | 0.70 | 0.85 | 0.607 | 0.68 | 0.76 | 149 ms |
| **hybrid: BM25 + e5-base INT8 + rerank** | **0.76** | **0.91** | **0.91** | **0.823** | **0.86** | **1.00** | 21.7 s |

Regenerate with `python scripts/results_table.py` (reads `eval/results/*.json`).

What the numbers say:

- **Lexical and dense search fail on different questions.** e5 fixes paraphrases BM25 cannot
  match ("пиво в парке" → *распитие алкогольных напитков в общественных местах*, "за свой счёт"
  → *без сохранения заработной платы*), but loses short term-like questions BM25 nails
  ("наказание за кражу", "мелкое хулиганство"). Fusion keeps both.
- **A weak dense model hurts the hybrid.** BM25 + potion (0.48 hit@5) is worse than BM25 alone
  (0.65): fusion only helps when both rankers are competent.
- **The cross-encoder is the biggest single gain**: +0.21 hit@5 and +0.24 hit@1 over the
  hybrid it reranks, fixing 11 questions and breaking none. It is also the main cost: scoring 30
  candidates takes ~20 s on 2 cores. Fewer candidates, a GPU, or reranking only when the hybrid's
  top scores are close are the obvious production trade-offs.
- **Model size vs. CPU budget.** multilingual-e5-large (0.5 chunks/s here, ~6 h for the corpus)
  was not practical; the INT8 export of e5-small embeds 1.4x faster than its FP32 export
  (5.9 vs 4.2 chunks/s), and e5-base INT8 runs at 3.7 chunks/s (~50 min for the 10,952 chunks).

Limitations: 54 questions is a dev set, not a benchmark — one question moves hit@k by ~2
points (~6 points on the 17 Kazakh ones). The Kazakh questions also turned out closer in wording
to the law than the Russian ones. A larger, held-out test set is part of stage 4.

## Generation

The model gets the top 5 articles (chunks of one article merged) as numbered sources and may
answer only from them. Every `[n]` in the answer is checked against the sources it was given; if
the sources do not answer the question, the answer must start with a fixed refusal sentence
(`В найденных статьях нет ответа на этот вопрос.` / `Табылған баптарда бұл сұраққа жауап жоқ.`).

Retrieval and generation are evaluated separately: `kzlaw eval contexts` stores the sources for
every question once (`eval/contexts.jsonl`, from hybrid + rerank), and `kzlaw eval generation`
runs an LLM on exactly those sources — so LLMs are compared on identical inputs, and generation
runs on any machine with an API key, without the vector index. The set is the 54 dev questions
plus 10 questions on topics outside the corpus (pension age, residence permits, child benefits,
vaccinations, driving licences — all regulated by acts that are not indexed).

### First run: Claude Haiku 5.5

| Metric | Value |
|---|---|
| Gold article cited, when it was among the sources (49 questions) | 0.92 |
| Gold article cited, end to end (54 questions) | 0.83 |
| Citations pointing to a source that does not exist | **0** |
| Answerable questions wrongly refused | **0** |
| Out-of-corpus questions refused with the agreed sentence | 0.30 |
| Cost of the run (242k input / 36k output tokens) | $0.04 |
| Median latency | 3.1 s |

Reading the answers rather than the numbers changed the picture:

- **No hallucinated answers on out-of-corpus questions.** In 6 of the 7 "missed refusals" the
  model said plainly that the sources do not contain the answer ("В найденных статьях нет
  конкретного возраста выхода на пенсию…") and then cited related norms — the state duty for a
  residence permit, the fine for living without one. The prompt had two conflicting rules
  ("refuse with this exact sentence" vs. "answer the part the sources cover"), and the model
  followed the second. Fix: the refusal sentence must *open* the answer, related norms may follow.
- **4 empty answers, all in Kazakh**, each exactly at the 1024-token output limit. Kazakh costs
  far more tokens per word, the answer was cut off, and the citations at its end were lost —
  this accounts for 3 of the 4 "gold article not cited" cases. Fix: 4096-token budget, and
  truncation is now recorded (`stop_reason`) and reported as its own metric.
- **Kazakh sources had no act name.** Adilet's `title_kz` is the long official name
  ("Қазақстан Республикасының Кодексі 2015 жылғы 23 қарашадағы…"), so the model could not tell
  the Labour Code from the Tax Code by title; the short title ("…Еңбек кодексі") is in the field
  named `title_ru`. Fixed in the parser and in the stored contexts.

A second run with these fixes is pending. (The Kazakh dense index was built before the title
fix; re-embedding it with the new context headers is a follow-up.)

## Project layout

```
configs/corpus.yaml        acts to ingest
src/kzlaw/
  config.py                settings (env / .env, prefix KZLAW_)
  ingest/                  adilet client, parser, chunker, pipeline
  retrieval/               BM25, ONNX embeddings + Qdrant, RRF hybrid, reranker
  generation/              prompts, numbered article sources, citation checks
  evaluation/              article-level hit@k / MRR; citation and refusal metrics
  llm/                     provider-agnostic LLM interface: Gemini, Claude
  cli.py                   `kzlaw` command
eval/                      question sets, stored contexts, results
scripts/results_table.py   README results table
tests/                     parser, chunker, retrieval and generation tests
```

The LLM layer is provider-agnostic: `KZLAW_LLM_PROVIDER=gemini|anthropic` switches the model
without touching the pipeline, which is what the model comparison in stage 4 relies on.

## Roadmap

- [x] **1. Ingestion** — Adilet client, structural parser (RU/KZ), article-level chunking, CLI, tests, CI
- [x] **2. Retrieval** — BM25, ONNX INT8 embeddings in Qdrant, RRF hybrid, cross-encoder
  reranking; 4 embedding models compared on a 54-question RU/KZ dev set
- [ ] **3. Generation** — answers only from retrieved articles, `[n]` citations validated
  against the sources, refusal contract, out-of-corpus questions; first Claude Haiku run done
  and analysed (0 invalid citations, 0 false refusals), second run with fixes pending
- [ ] **4. Evaluation** — 100+ question set with gold articles; recall@k, MRR, faithfulness,
  answer relevance; embedding-model and LLM (Gemini vs Claude) comparison tables
- [ ] **5. Serving** — FastAPI API, Celery + Redis ingestion jobs, Docker Compose, web UI demo
