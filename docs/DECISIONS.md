# AskMyDoc v2 – Design decisions

Each stage below lists the options tested, what was chosen and the evidence. Numbers come from `eval/results/`.

## Stage 0 – Use case and corpus
- **Use case:** question answering over UK consumer-credit, consumer-rights and insurance law, HMRC manuals and commercial contracts, for three user roles (public, adviser, compliance).
- **Corpus:** openly licensed sources only – legislation.gov.uk and HMRC manuals (Open Government Licence v3.0) and CUAD v1 contracts (CC BY 4.0). Raw files are downloaded by script with a SHA-256 manifest; they are not stored in the repository.

## Stage 1 – Parsing and metadata
- **Choice:** source-specific parsers (legislation XML, HMRC HTML→Markdown, CUAD text) that keep section numbers, headings and version dates instead of a generic PDF loader.
- **Why:** answers must cite the exact section, and current vs enacted versions of an Act must be told apart.

## Architecture – persistent knowledge base with permissions
- **Choice:** a fixed, persistent library in PostgreSQL + pgvector rather than per-user uploads.
- **Permissions:** three roles enforced by database Row-Level Security, with the application also filtering by role. In every experiment 0 restricted chunks were returned; all 9 permission tests pass.

## Stage 2 – Evaluation set before building
- **Choice:** build the test set first, then measure every later choice against it.
- **Set:** 98 questions (68 scoreable for retrieval) covering lookups, casual-wording paraphrases paired with formal versions, version questions, multi-hop, Schedule-dependent, absent-information, permission-denied and refusal cases.
- **Checks:** every answer key carries verbatim supporting quotes checked by script; every number in a key appears in its source; a second model from a different vendor reviewed all answer keys and flagged rows were fixed.

## Stage 3 – Chunking
| Variant (BM25, 47 questions) | R@5 | R@10 | MRR |
|---|---|---|---|
| v1 baseline (500 characters, 15% overlap) | 0.574 | 0.617 | 0.514 |
| Structure-aware + heading path | **0.723** | **0.766** | **0.573** |

**Decision:** structure-aware chunks with the heading path added to the indexed text – the largest single improvement (contract R@10 0.44 → 1.00).

## Stage 4 – Embeddings
| Model (dense, 47 questions) | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| text-embedding-3-small | 0.638 | 0.851 | 0.872 | 0.705 |
| text-embedding-3-large | **0.745** | **0.894** | **0.957** | **0.816** |

**Decision:** text-embedding-3-large, stored as halfvec(3072).

## Stages 5–6 – Vector store and retrieval method
| Method (68 questions, current-law default) | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Dense (adopted) | **0.779** | **0.956** | 0.971 | **0.864** |
| Best hybrid (dense ×5 + BM25, RRF) | 0.735 | 0.912 | 1.000 | 0.822 |
| Keyword only (BM25) | 0.397 | 0.647 | 0.706 | 0.504 |

**Decision:** dense only. Every fusion setting tested scored at or below dense on R@1, R@5 and MRR, so hybrid search was not adopted despite being the usual recommendation.

## Stage 7 – Reranking
| Method (dense top-20, 68 questions) | R@1 | R@5 | MRR | Casual R@1 |
|---|---|---|---|---|
| Dense only | 0.779 | 0.956 | 0.864 | 0.714 |
| bge-reranker-v2-m3 replacing the dense order | 0.765 | 0.971 | 0.864 | 0.524 |
| Dense ×2 + bge blend (RRF) | **0.838** | 0.971 | **0.892** | **0.810** |

**Decision:** the reranker alone hurt casual-wording questions; blending it with the dense rank kept its gains without that loss. The blend is a **candidate, not adopted**: its weight was chosen on the same questions it is scored on, so it must be re-tested on new held-out questions.

## Finding – "not found" needs more than a threshold
Similarity scores for answerable and absent-information questions overlap, so a score threshold cannot reliably detect "not in the documents". Refusals will need a relevance or groundedness check at the generation stage.

## Limits of these numbers
The test set is small (one question ≈ 1.5 percentage points) and settings were chosen on the same set they are reported on, so results are optimistic. A held-out question set is planned.
