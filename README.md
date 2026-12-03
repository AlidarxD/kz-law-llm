# KZ Law RAG

Question answering over the legislation of the Republic of Kazakhstan in **Russian and Kazakh**.
Every answer comes only from the current text of the law and cites the exact article it relies on;
when the indexed law does not answer the question, the system says so instead of guessing.

[![CI](https://github.com/AlidarxD/kz-law-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/AlidarxD/kz-law-llm/actions/workflows/ci.yml)
[![Eval](https://github.com/AlidarxD/kz-law-llm/actions/workflows/eval.yml/badge.svg)](https://github.com/AlidarxD/kz-law-llm/actions/workflows/eval.yml)
· Python 3.10+ · runs on CPU · *not legal advice*

**Stack:** BM25 + multilingual-e5 (ONNX INT8) + RRF + cross-encoder reranking · Qdrant ·
Claude / Gemini · FastAPI · Celery + Redis · Docker · Kubernetes (Kustomize, kind e2e in CI)

## Results at a glance

Measured on 54 everyday-language questions (37 RU, 17 KZ) with gold articles, plus 10 questions
on topics outside the corpus. Retrieval on a 2-core CPU, generation with Claude Haiku 5.5.

| | |
|---|---|
| Correct article among the 5 sources given to the LLM | **0.91** (BM25 alone: 0.65) |
| Correct article cited, when it was retrieved | **1.00** |
| Correct article cited, end to end | **0.91** |
| Out-of-corpus questions refused | **1.00** |
| Citations to a source that was not given | **0** |
| Answerable questions wrongly refused | **0** |
| Answers with no unsupported or contradicted claim ([LLM judge](#faithfulness-llm-judge), caught 10/10 planted errors) | **0.98** (Gemini Flash-Lite: 0.96, [compared](#claude-vs-gemini-judged-crosswise)) |
| Cost of the 64-question evaluation run | **$0.04** |

Every remaining error is a retrieval miss, and in 4 of those 5 cases the model refused rather
than answer from the wrong articles.

## Example

```
$ kzlaw ask "Можно ли пить пиво в парке?" -p anthropic
```

> Нет, распитие алкогольных напитков в парке, как в другом общественном месте, запрещено.
> Статья 440 Кодекса об административных правонарушениях устанавливает штраф в размере пяти
> месячных расчетных показателей за распитие алкогольных напитков на улицах и в других
> общественных местах [1]. […] Источники прямо не называют пиво, но оно относится к алкогольным
> напиткам, а парк является общественным местом.
>
> [1] Об административных правонарушениях — Статья 440: https://adilet.zan.kz/rus/docs/K1400000235#z1485

*"Can I drink beer in a park?" — the question never uses the law's wording ("consumption of
alcoholic beverages in public places"); the hybrid retriever and the reranker find Article 440
anyway, and the answer marks the step it inferred.*

## Why

General-purpose LLMs answer questions about Kazakhstan law from memory. They mix up editions —
a new Constitution has been in force since 01.07.2026 and a new Tax Code since 01.01.2026 — invent
article numbers, and are weak in Kazakh. This project fetches the current text from the official
source, retrieves the relevant articles and lets the model answer only from them, with links a
reader can check.

## How it works

```mermaid
flowchart LR
  subgraph Offline indexing
    A[Adilet JSON API<br/>7 codes, RU + KZ] --> B[Parser<br/>7,844 articles]
    B --> C[Chunker<br/>article = chunk<br/>10,952 chunks]
    C --> D[(BM25<br/>sparse matrix)]
    C --> E[(Qdrant<br/>e5-base INT8)]
  end
  subgraph Query
    Q[Question<br/>RU or KZ] --> H[Hybrid search<br/>BM25 + dense, RRF]
    D -.-> H
    E -.-> H
    H --> R[Reranker<br/>bge-reranker-v2-m3 INT8<br/>top 30 to top 5]
    R --> L[LLM<br/>sources only]
    L --> V{Citations valid?<br/>refusal sentence?}
    V --> O[Answer with links<br/>or refusal]
  end
```

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,dense,llm]"
cp .env.example .env                 # add ANTHROPIC_API_KEY and/or GOOGLE_API_KEY

kzlaw ingest all                     # download, parse and chunk the corpus (~2 min)
kzlaw index build -m e5-base-int8    # embed with ONNX INT8 and load into Qdrant (~50 min on 2 cores)
kzlaw ask "Сколько дней отпуска положено работнику?" -m e5-base-int8 -p anthropic
pytest
```

`kzlaw search` shows retrieved articles without an LLM; `--method bm25` works without building
the vector index. Evaluation commands are listed under [Evaluation](#evaluation).

## Corpus

Source: [adilet.zan.kz](https://adilet.zan.kz), the official legal information system of
Kazakhstan. The current edition of each act is downloaded in both languages
(`configs/corpus.yaml`):

| Act | Adilet code | Articles (RU / KZ) | Repealed, not indexed | Chunks (RU / KZ) |
|---|---|---|---|---|
| Constitution (in force since 01.07.2026) | `K2600000000` | 96 / 96 | 0 / 0 | 108 / 107 |
| Civil Code, General part | `K940001000_` | 425 / 425 | 9 / 7 | 455 / 452 |
| Civil Code, Special part | `K990000409_` | 744 / 742 | 6 / 4 | 788 / 784 |
| Labour Code | `K1500000414` | 227 / 227 | 3 / 3 | 333 / 328 |
| Code of Administrative Offences | `K1400000235` | 1,079 / 1,079 | 58 / 55 | 1,413 / 1,378 |
| Criminal Code | `K1400000226` | 504 / 504 | 13 / 13 | 609 / 598 |
| Tax Code (in force since 01.01.2026) | `K2500000214` | 848 / 848 | 0 / 0 | 1,810 / 1,789 |
| **Total** | | **7,844** | | **10,952** |

Article numbering has no gaps in any act in either language.

## Ingestion

- **Fetching.** Adilet is a single-page app; its document page calls
  `GET /api/documents/by-ngr/<code>?language=rus|kaz`, which returns metadata and the full HTML
  text of the current edition. Requests are throttled, retried with exponential backoff and
  cached on disk with atomic writes.
- **Parsing.** The HTML is flattened into heading / body / footnote lines, then rebuilt into
  `Part › Section › Chapter › Paragraph › Article`. Both heading layouts used on Adilet are
  handled, as are untitled constitutional articles, Kazakh numbering (`N-бап`, `N-тарау`,
  `N-бөлім`) and tables. Amendment footnotes are moved out of the article text, publisher notes
  are dropped, repealed articles are flagged and not indexed.
- **Chunking.** One article is one chunk whenever it fits, because the article is the unit a
  lawyer cites and usually holds the whole answer. Long articles are split on paragraph
  boundaries (≤ 2,000 characters, one paragraph of overlap). Each chunk is embedded with a context
  header (`Act › Chapter › Article N. Title`), so a fragment such as "2) …" stays retrievable,
  and carries a deep link to the article on Adilet.

### Data quality notes

Running the parser on the full corpus — not just on samples — and checking numbering gaps and
RU/KZ differences surfaced quirks of the source. Each one is now handled and covered by a test:

| Quirk in the source | Risk | Handling |
|---|---|---|
| Repealed article keeps its heading; the repeal is only in a footnote | citing a norm no longer in force | detected from the footnote, not indexed |
| Latin *C* in "Статья" (two articles of the Code of Administrative Offences) | articles silently lost | Latin look-alike letters folded before matching |
| Chapter and article in one heading, no `<br>` | article lost | heading split |
| Kazakh headings without "бап" ("54-1. …", "810-812.") | gaps | accepted only when the number continues the sequence |
| Misspelt publisher notes ("ЗҚАИ-ның ескертрпесі!") before a *future* edition | future text mixed into current | note and the paragraph it annotates dropped |
| Kazakh short title is in the field named `title_ru`; `title_kz` is the long official name | Kazakh sources had no act name | correct field used |
| RU and KZ editions out of sync (art. 434-3 only in RU, 889-1 only in KZ) | answers differ by language | each edition kept as published |

## Retrieval

| Component | Choice | Why |
|---|---|---|
| Lexical | BM25 (Lucene IDF, k1 = 1.2, b = 0.75) on a scipy sparse matrix, one index per language | exact legal terms; 2 s to build, < 1 ms per query |
| Russian tokens | Snowball stemmer + stop words | inflection |
| Kazakh tokens | 6-character prefix + stop words | agglutinative, no Snowball stemmer |
| Abbreviations | НДС, ИПН, КоАП, ҚҚС, ЖТС … expanded in the query | the acts spell them out |
| Dense | multilingual-e5 via ONNX Runtime (fastembed), Qdrant, language filter | paraphrased everyday questions |
| Fusion | reciprocal rank fusion, k = 60 | BM25 and cosine scores are not comparable; RRF needs no tuning |
| Reranking | bge-reranker-v2-m3, INT8 ONNX, top 30 → top 5 | a cross-encoder reads question and article together |

Everything runs through ONNX Runtime instead of PyTorch so the pipeline works on a 2-core CPU.
Prompt templates (`query:` / `passage:` for e5) are set per model in `retrieval/embeddings.py`.

### Results

Article-level metrics on the dev set (several chunks of one article count once):

| Method | hit@1 | hit@5 | hit@10 | MRR@10 | hit@5 RU | hit@5 KZ | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 | 0.35 | 0.65 | 0.72 | 0.477 | 0.57 | 0.82 | < 1 ms |
| dense: potion-multilingual-128M | 0.13 | 0.31 | 0.54 | 0.233 | 0.32 | 0.29 | 126 ms |
| dense: multilingual-e5-small INT8 | 0.44 | 0.69 | 0.80 | 0.551 | 0.65 | 0.76 | 116 ms |
| dense: multilingual-e5-base INT8 | 0.48 | 0.74 | 0.81 | 0.582 | 0.76 | 0.71 | 151 ms |
| hybrid: BM25 + potion | 0.24 | 0.48 | 0.74 | 0.372 | 0.38 | 0.71 | 106 ms |
| hybrid: BM25 + e5-small INT8 | 0.44 | 0.76 | 0.81 | 0.573 | 0.68 | 0.94 | 119 ms |
| hybrid: BM25 + e5-base INT8 | 0.52 | 0.70 | 0.85 | 0.607 | 0.68 | 0.76 | 149 ms |
| **hybrid: BM25 + e5-base INT8 + rerank** | **0.76** | **0.91** | **0.91** | **0.823** | **0.86** | **1.00** | 21.7 s |

Regenerate with `python scripts/results_table.py`.

- **Lexical and dense search fail on different questions.** e5 matches paraphrases BM25 cannot
  ("пиво в парке" → *распитие алкогольных напитков в общественных местах*; "за свой счёт" →
  *без сохранения заработной платы*) but loses short term-like questions BM25 gets right
  ("наказание за кражу"). Fusion keeps both.
- **A weak dense model hurts the hybrid.** BM25 + potion (0.48 hit@5) is worse than BM25 alone
  (0.65): fusion helps only when both rankers are competent.
- **The cross-encoder is the largest single gain and the largest cost.** +0.21 hit@5 and +0.24
  hit@1 over the hybrid it reranks — 11 questions fixed, none broken — at ~20 s per query on 2
  cores. A GPU, fewer candidates, or reranking only when the hybrid's top scores are close are
  the production trade-offs.
- **Model size vs. CPU budget.** multilingual-e5-large embeds 0.5 chunks/s here (~6 h for the
  corpus). The INT8 export of e5-small runs 1.4× faster than its FP32 export (5.9 vs 4.2
  chunks/s); e5-base INT8 runs at 3.7 chunks/s (~50 min for the corpus).

## Generation

The LLM receives the top 5 **articles** (chunks of one article merged in order) as numbered
sources and may answer only from them:

- no norms, figures or article numbers from the model's own memory — the sources are current;
- every factual sentence ends with `[n]`; each `[n]` is checked in code against the sources
  actually given;
- if the sources do not answer the question, the answer **starts** with a fixed sentence
  (`В найденных статьях нет ответа на этот вопрос.` / `Табылған баптарда бұл сұраққа жауап жоқ.`)
  and may then mention closely related norms. A fixed sentence lets code detect a refusal — for
  the UI and for evaluation.

The provider is a one-line setting (`KZLAW_LLM_PROVIDER=anthropic|gemini`) behind a common
`LLMProvider` interface.

### Two runs with Claude Haiku 5.5

| Metric (64 questions) | v1 | v2 |
|---|---|---|
| Gold article cited, when it was among the sources (49) | 0.92 | **1.00** |
| Gold article cited, end to end (54) | 0.83 | **0.91** |
| Out-of-corpus questions refused (10) | 0.30 | **1.00** |
| Empty or truncated answers | 4 | **0** |
| Invalid citations / false refusals | 0 / 0 | **0 / 0** |
| Cost of the run | $0.042 | $0.043 |

Reading the v1 answers, not just the metrics, found three causes:

1. **The low refusal rate was a prompt bug, not hallucination.** In 6 of 7 "missed refusals" the
   model wrote that the sources lack the answer in its own words and cited related norms. Two
   rules conflicted ("refuse with this exact sentence" vs. "answer the part the sources cover").
   The refusal sentence now has to open the answer.
2. **Four empty answers, all in Kazakh, each at the 1,024-token limit.** Kazakh costs far more
   tokens per word; the answers were cut off before their citations. The budget is now 4,096 and
   `stop_reason` is recorded and reported as a metric.
3. **Kazakh sources had no act name** (see the `title_ru` quirk above).

## Evaluation

Retrieval and generation are evaluated separately, so a number points at one component:

```bash
kzlaw eval retrieval -m e5-base-int8 --methods bm25,dense,hybrid,hybrid+rerank
kzlaw eval contexts --method hybrid+rerank -m e5-base-int8   # store the sources per question
kzlaw eval generation --provider anthropic                    # run an LLM on exactly those sources
```

Stored contexts (`eval/contexts.jsonl`) mean LLMs are compared on identical inputs, and the
generation run needs only an API key, not the vector index.

| Set | Size | Purpose |
|---|---|---|
| `eval/questions_dev.jsonl` | 54 (37 RU, 17 KZ) | everyday wording, gold `(act, article)` pairs checked against the corpus |
| `eval/questions_unanswerable.jsonl` | 10 (6 RU, 4 KZ) | pension age, residence permits, child benefits, vaccinations, driving licences — governed by acts not in the corpus |

### Faithfulness (LLM judge)

Citation metrics show *which* articles an answer cites, not whether what it says follows from
them. `kzlaw eval faithfulness` has a judge model split every answer into atomic claims
(numbers, deadlines, conditions, rights, obligations) and label each against the text of the
articles the answering model was given.

```bash
kzlaw eval faithfulness eval/results/generation_claude-haiku-5-5_v2.json \
  --judge anthropic --judge-model claude-sonnet-5-5
```

Claude Haiku 5.5 answers (v2 prompt, 64 questions, 50 answered rather than refused), judged by
Claude Sonnet 5.5:

| Metric | Value |
|---|---|
| Answers with no unsupported or contradicted claim | **98 %** (49 / 50; RU 97 %, KZ 100 %) |
| Claims supported / partial / unsupported / contradicted | 97.4 % / 2.0 % / 0.6 % / 0 % (342 claims) |
| Claims whose *cited* articles alone support them | 98.8 % |
| Claims without any citation | 2.9 % |
| **Judge calibration**: answers with one planted wrong number that the judge flagged | **10 / 10** — each time on exactly the altered claim, as "contradicted" |
| Judge cost | $0.98 (233 k input, 51 k output tokens) |

The one unfaithful answer (beer in a park) adds two premises the articles do not state: that
beer is an alcoholic drink and that a park is a public place. True, but not grounded — the
kind of gap the deterministic metrics cannot see.

### Claude vs. Gemini, judged crosswise

A judge may be lenient towards its own model family, so both answer sets were judged by both a
Claude and a Gemini model. Same 64 stored contexts, same prompt (v2), same judge prompt; the
runs happen on GitHub Actions ([eval.yml](.github/workflows/eval.yml)) with the API keys in
repository secrets.

| | Claude Haiku 5.5 | Gemini 3.1 Flash-Lite |
|---|---|---|
| Correct article cited, end to end | 0.91 | 0.91 |
| Out-of-corpus questions refused / answerable wrongly refused | 1.00 / 0 | 1.00 / 0 |
| Invalid citations | 0 | 0 |
| Latency p50 | 3.0 s | **0.9 s** |
| Output tokens (64 questions) | 37 k | 10 k |
| Cost of the run | $0.043 | **$0.022** (paid-tier price) |
| Faithful answers — judged by **Claude Sonnet 5.5** | 98 % (49/50) | 96 % (48/50) |
| Faithful answers — judged by **Gemini 3.1 Flash-Lite** | 98 % (49/50) | 98 % (49/50) |
| Claims marked partial — Sonnet judge / Gemini judge | 2.0 % / 0.6 % | 5.1 % / 0.7 % |
| Judge calibration (planted wrong numbers caught) | 10/10 by both judges | 10/10 by both judges |

What this shows:

- **On citations and refusals the two models are indistinguishable** — both inherit the same
  retrieval, and every remaining error is a retrieval miss. Flash-Lite is three times faster,
  half the price and far more terse.
- **The stronger judge finds real errors in the terser answers.** Sonnet flagged two Gemini
  answers as contradicting the law: one merged "up to five years" and "from ten to fifteen
  years" into "from five to fifteen years"; the other counted the inheritance deadline from the
  death of the *heir* (мұрагер) instead of the *testator* (мұра қалдырушы) — a legally material
  error in a Kazakh answer. It also rated 5 % of Gemini's claims only partially supported:
  conditions dropped by compression.
- **The lite judge is lenient, including towards itself.** Gemini rated its own answers 98 % and
  marked under 1 % of claims as partial, where Sonnet marked 5 %. Both judges caught every planted
  number, so calibration on numbers is necessary but not sufficient: it does not catch a judge
  that waves through a dropped condition. Reported scores should come from the stronger judge.
- There is no sign of Sonnet favouring Claude: both judges give Haiku 98 %; Gemini's one flag on
  Haiku ("up to 15 days" of arrest where the article says "15 days") is a fair catch.

Judging cost: $0.98 / $0.91 with Sonnet; the Gemini judge ran on the free tier.

**Limitations.** 54 questions is a dev set, not a benchmark: one question moves hit@k by ~2
points (~6 on the 17 Kazakh ones), and the v2 prompt was fixed on the same questions. The Kazakh
questions turned out closer to the law's wording than the Russian ones. Generation metrics are
deterministic checks of citations and refusals; faithfulness is judged by an LLM (above), with
the calibration check as the guard against a lenient judge. INT8 vs. FP32 was compared on speed, not on retrieval quality.

## Serving

```bash
pip install -e ".[dense,llm,serve]"
kzlaw serve                          # http://127.0.0.1:8000 — demo page; OpenAPI docs at /docs
```

| Endpoint | |
|---|---|
| `GET /v1/search?q=…&lang=ru\|kk&code=…&k=5` | articles for a query, no LLM |
| `POST /v1/ask` `{"question": "…"}` | grounded answer: text, cited articles with links, `refused`, invalid citations, latency |
| `GET /v1/articles/{code}/{number}?lang=…` | full text of one article |
| `GET /v1/codes` | acts in the index |
| `POST /v1/jobs/ingest`, `POST /v1/jobs/index`, `GET /v1/jobs/{id}` | background re-ingestion and re-embedding (admin bearer token; off unless `KZLAW_API_ADMIN_TOKEN` is set) |
| `GET /healthz`, `GET /readyz` | liveness; readiness reports whether an index is loaded |

- **Blocking work off the event loop.** Retrieval (ONNX on CPU) and the LLM call run in worker
  threads behind a capacity limiter (`KZLAW_API_MAX_CONCURRENCY`), so a burst queues instead of
  oversubscribing the CPU with parallel cross-encoder passes.
- **Errors say what is wrong, not how.** No index → `503` naming the command to run; LLM not
  configured → `503`; provider failure → `502` without upstream details.
- **Background jobs** run on Celery with Redis as broker and result store: late acknowledgement
  (a crashed worker's job is redelivered), prefetch 1, and a Redis lock so only one ingestion or
  index build runs at a time.
- The demo page inserts the model's answer as text nodes only (no `innerHTML`), turning `[n]`
  into links to the cited articles.

## Deployment

### Docker Compose

```bash
cp .env.example .env                 # LLM API key, KZLAW_API_ADMIN_TOKEN
docker compose up -d --build         # api, worker, redis, qdrant
curl -X POST localhost:8000/v1/jobs/ingest -H "Authorization: Bearer $KZLAW_API_ADMIN_TOKEN"
```

### Kubernetes

Kustomize manifests in [`deploy/k8s`](deploy/k8s): a `base` and two overlays — `kind` (local
cluster, used by CI) and `prod` (multi-node).

```bash
kind create cluster --name kzlaw
docker build -t kz-law-llm:ci . && kind load docker-image kz-law-llm:ci --name kzlaw
kubectl apply -k deploy/k8s/overlays/kind
kubectl -n kzlaw port-forward svc/api 8080:80
```

| Object | Purpose |
|---|---|
| `Deployment/api` + `Service` + `HorizontalPodAutoscaler` (CPU 70 %, 2–6 replicas) + `PodDisruptionBudget` | stateless API; rolling updates with `maxUnavailable: 0`, startup/liveness/readiness probes, `preStop` delay so the endpoint is drained before shutdown, topology spread across nodes |
| `Deployment/worker` (`Recreate`) | Celery worker; one replica, long grace period for running jobs, `celery inspect ping` liveness |
| `StatefulSet/redis`, `StatefulSet/qdrant` | broker and vector store with persistent volumes |
| `PersistentVolumeClaim` ×2 | chunks and ONNX models shared by API and worker (`ReadWriteMany` in `prod`) |
| `CronJob/ingest-weekly` | enqueues a corpus refresh through the API every Monday (Asia/Almaty) |
| `Ingress` | ingress-nginx with per-IP rate limit; TLS via cert-manager in `prod` |
| `NetworkPolicy` | default deny; API only from the ingress controller, Redis and Qdrant only from API and worker |
| `ConfigMap` (generated) / `Secret` | settings; API keys and the admin token are created out of band |

Every pod runs under the **restricted** Pod Security Standard, enforced on the namespace:
non-root, read-only root filesystem, all capabilities dropped, `RuntimeDefault` seccomp, no
service-account token, memory limits.

CI checks the manifests three ways: `tests/test_k8s_manifests.py` (selectors, services, volumes,
secret keys, patch targets, pod security), `kubeconform` against the Kubernetes 1.33 schemas,
and a **kind** job that builds the image, deploys the overlay into a real cluster, waits for
every rollout and smoke-tests the API, the Redis-backed job API and the worker.

## Project layout

```
configs/corpus.yaml        acts to ingest
packages/kz-law-retrieval/ installable retrieval package (see below)
src/kzlaw/
  config.py                settings (env / .env, prefix KZLAW_)
  ingest/                  Adilet client, parser, chunker, pipeline
  retrieval/               maps settings onto the retrieval package
  generation/              prompts, numbered article sources, citation and refusal checks
  evaluation/              retrieval metrics; citation, refusal and cost metrics
  llm/                     provider-agnostic interface: Claude, Gemini
  api/                     FastAPI app, job queue, demo page
  worker.py                Celery jobs: ingestion, index builds
  cli.py                   `kzlaw` command
deploy/k8s/                Kustomize base + kind / prod overlays
eval/                      question sets, stored contexts, results (JSON)
scripts/                   README results table, regression metrics
tests/                     parser, chunker, evaluation and generation tests (fake LLM)
```

## Retrieval as a package

The retrieval layer — BM25, multilingual-e5 ONNX embeddings, Qdrant, RRF fusion, the
cross-encoder reranker and chunk loading — is the package
[`kz-law-retrieval`](packages/kz-law-retrieval), so other projects can reuse it without the
ingestion and generation code:

```bash
pip install "kz-law-retrieval[dense] @ git+https://github.com/AlidarXD/kz-law-llm#subdirectory=packages/kz-law-retrieval"
```

```python
from kz_law_retrieval import Retriever, RetrieverConfig

retriever = Retriever.from_config(RetrieverConfig(data_dir=Path("data")))
retriever.search("Сколько дней отпуска?", lang="ru", top_k=5)  # list[Article]
retriever.search("сверхурочная работа", lang="ru", code="K1500000414")  # one act only
retriever.get_article("K1500000414", "88", lang="kk")  # full text or None
```

The app depends on it as a local path dependency and keeps generation, citation checks and
evaluation. `scripts/regression_metrics.py` checks that a change to retrieval leaves every
retrieval metric and the stored answers' refusal and citation checks unchanged, without
LLM calls.

## Roadmap

- [x] **1. Ingestion** — Adilet client, structural RU/KZ parser, article-level chunking, CLI, tests, CI
- [x] **2. Retrieval** — BM25, ONNX INT8 embeddings in Qdrant, RRF hybrid, cross-encoder
  reranking; 4 embedding models compared
- [x] **3. Generation** — sources-only answers, validated citations, refusal contract, two
  evaluated runs with Claude Haiku 5.5
- [ ] **4. Evaluation** — done: LLM-judged faithfulness with judge calibration, Claude vs.
  Gemini with crosswise judges. Open: held-out set of 100+ questions, INT8 vs. FP32 quality,
  bge-m3, reranker candidate-count curve, re-embedding the Kazakh index with the corrected act
  titles
- [x] **5. Serving** — FastAPI, Celery + Redis background jobs, Docker Compose, Kubernetes
  (Kustomize, HPA, NetworkPolicy, restricted pod security, kind e2e in CI), web demo

---

The answers are generated from legal texts by a language model and are **not legal advice**.
Always check the linked article on [adilet.zan.kz](https://adilet.zan.kz).
