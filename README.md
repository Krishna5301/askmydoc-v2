# AskMyDoc v2: evidence-driven RAG for UK financial regulation and contracts

> **Try it:** [Retrieval Explorer](https://krishnachaitanyamakthala.com/askmydoc-v2.html) — pick a test question and see what each method retrieved, with the correct section marked.

> **Status: in progress.** The retrieval stages (parsing → evaluation set → chunking → embeddings → vector store → retrieval → reranking) are built and measured. Query rewriting, answer generation, guardrails, API and deployment are next.

AskMyDoc v2 is a ground-up rebuild of [AskMyDoc v1](https://github.com/Krishna5301/AskMyDoc), a general "chat with your PDF" app built on default settings. v2 answers questions over a fixed library of UK legal and regulatory documents for three user roles. **Every design choice is tested on a fixed evaluation set before it is adopted.** Nothing was chosen because it "sounds advanced".

## Corpus (all openly licensed)

| Source | What it is | Licence |
|---|---|---|
| legislation.gov.uk | Consumer Credit Act 1974, Consumer Rights Act 2015, Insurance Act 2015, CIDRA 2012 (current and enacted versions) | Open Government Licence v3.0 |
| HMRC internal manuals | Debt Management & Banking; Savings & Investment | Open Government Licence v3.0 |
| CUAD v1 (Atticus Project) | 510 commercial contracts with expert clause labels | CC BY 4.0 |

Raw files are not stored in this repository. `scripts/download_corpus.py` downloads them and writes a manifest with a SHA-256 hash for each file. See `data/SOURCES.md`.

## Architecture (current)

```
download → parse (XML / HTML→Markdown / TXT) → structure-aware chunks (+ heading path)
        → OpenAI text-embedding-3-large → PostgreSQL + pgvector (halfvec 3072)
        → role-filtered dense search (Row-Level Security) → [optional] reranker blend → top-k
```

- **Permissions enforced by the database.** Three roles (external / adviser / compliance) are enforced with PostgreSQL Row-Level Security, and the app also filters by role. In every experiment, **0 restricted chunks** were returned, and all 9 permission tests pass.
- **Time-aware.** Current law is the default; enacted versions are used only when the question asks about history.

## Evaluation set

- **98 questions**, 68 of them scoreable for retrieval. They include:
  - lookups;
  - casual-wording paraphrases (each paired with a formal version);
  - version questions;
  - multi-hop questions;
  - Schedule-dependent questions;
  - absent-information questions;
  - permission-denied tests;
  - refusals.
- **Answer keys:** each key cites exact unit IDs. Contract keys use CUAD expert-labelled spans.
- **Validation:**
  - every key carries verbatim supporting quotes, checked by a script (0 failures);
  - every number in a key appears in its source;
  - a model from a different vendor reviewed all 75 answer keys, and the flagged rows were triaged and fixed.

## Results so far (retrieval)

**Chunking** (BM25 keyword search, 47 questions):

| Variant | R@5 | R@10 | MRR |
|---|---|---|---|
| v1 baseline (500 characters, 15% overlap) | 0.574 | 0.617 | 0.514 |
| Structure-aware + heading path | **0.723** | **0.766** | **0.573** |

**Embeddings** (dense search, enriched text, 47 questions):

| Model | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| text-embedding-3-small | 0.638 | 0.851 | 0.872 | 0.705 |
| text-embedding-3-large | **0.745** | **0.894** | **0.957** | **0.816** |

**Retrieval on pgvector** (68 questions, current-law default):

| Method | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Dense (adopted) | **0.779** | **0.956** | 0.971 | **0.864** |
| Best hybrid (dense ×5 + BM25, RRF) | 0.735 | 0.912 | 1.000 | 0.822 |
| Keyword only (BM25) | 0.397 | 0.647 | 0.706 | 0.504 |

**Reranking** (dense top-20, 68 questions):

| Method | R@1 | R@5 | MRR | Casual R@1 |
|---|---|---|---|---|
| Dense only | 0.779 | 0.956 | 0.864 | 0.714 |
| bge-reranker-v2-m3 replacing the dense order | 0.765 | 0.971 | 0.864 | 0.524 |
| Dense ×2 + bge blend (RRF) | **0.838** | 0.971 | **0.892** | **0.810** |

### What we learned

- **Adding the heading path to the indexed text** was the largest single improvement. Contract R@10 went from 0.44 to 1.00.
- **Hybrid search did not beat dense search** on this corpus. Every fusion setting tested scored at or below dense on R@1, R@5 and MRR, so dense-only is the default.
- **The reranker alone hurt casual-wording questions.** Blending it with the dense rank kept its gains on formal and contract questions without that loss. This is a candidate, **not yet adopted**: the blend weight was chosen on the same questions it is scored on, so it must be re-tested on new held-out questions.
- **A similarity threshold cannot reliably detect "not found".** The scores for answerable and absent questions overlap, so refusals will need a relevance or groundedness check at the generation stage.

## Transparency note

- The test set is small (68 scoreable questions): **one question ≈ 1.5 percentage points**, and differences of 1–3 questions are not significant.
- Settings were chosen on the same test set they are reported on, so these numbers are **optimistic**. A held-out question set is planned.
- Every answer key was checked by script against verbatim source quotes and reviewed by a second model from a different vendor, but **not reviewed by a lawyer**.
- This is a portfolio engineering project. **It does not give legal advice.**

## Repository layout

```
src/parsing/      legislation.py, hmrc.py, cuad.py
src/chunking/     strategies.py (v1 baseline, recursive, structure-aware + parents)
src/retrieval/    search.py (dense, keyword, RRF fusion, role filter)
src/auth/         auth.py (JWT + bcrypt, demo roles)
db/schema.sql     chunks table, halfvec(3072), full-text column, Row-Level Security
scripts/          download, parse, chunking/embedding/retrieval/rerank experiments, golden-set validation
eval/             golden_set.jsonl, results/*.json
tests/            parsing, chunking, permission tests
docs/DECISIONS.md     each stage: options tested, the decision and the evidence
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-data.txt -r requirements-embed.txt -r requirements-db.txt
cp .env.example .env            # add OPENAI_API_KEY (never commit .env)
python scripts/download_corpus.py && python scripts/parse_corpus.py
# PostgreSQL 17 + pgvector 0.8 required
psql -d askmydoc_v2 -f db/schema.sql
python scripts/load_index.py && python scripts/seed_users.py   # demo users only
python -m pytest -q
python scripts/eval_retrieval_pg.py
```

## Roadmap

Query rewriting (casual wording) → generation with citations → guardrails and refusal → LangGraph fallback → evaluation of generated answers (judge from a different vendor) → tracing, latency and cost → FastAPI + Docker + CI → cloud deployment.
