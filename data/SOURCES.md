# AskMyDoc v2 - Corpus Sources and Licences

All documents in this corpus are openly licensed. Licences were checked on the
publisher's own pages on 14 Oct 2026. Raw files are fetched by
`scripts/download_corpus.py`; every file is listed in `data/raw/manifest.csv`
with its URL, licence and SHA-256.

| # | Source | Documents | Licence | Attribution required |
|---|---|---|---|---|
| 1 | legislation.gov.uk (The National Archives) | Consumer Credit Act 1974; Insurance Act 2015; Consumer Insurance (Disclosure and Representations) Act 2012; Consumer Rights Act 2015 - current revised text and enacted text (CLML XML) | Open Government Licence v3.0 | "Contains public sector information licensed under the Open Government Licence v3.0." |
| 2 | GOV.UK - HMRC internal manuals | Debt Management and Banking Manual; Savings and Investment Manual (crawled pages) | Open Government Licence v3.0 (stated in GOV.UK page footer) | Same as above |
| 3 | CUAD v1 - The Atticus Project | 510 commercial contracts + 13,000+ expert clause labels (41 categories) | CC BY 4.0 (Zenodo record 4595826; Hugging Face card) | Cite: Hendrycks et al., "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review", arXiv:2103.06268; DOI 10.5281/zenodo.4595826 |

## Considered and excluded

| Source | Reason |
|---|---|
| FCA Handbook | Reproduction requires an FCA Handbook licence (possibly a fee). |
| PRA Rulebook | Reuse requires authorisation from the PRA Firm Enquiries Team. |
| Insurer policy wordings | Copyright of each insurer; not openly licensed. |
| FinanceBench (open sample, 150 Qs) | No licence file in the official repo (patronus-ai/financebench). Possible later use for private evaluation only, with citation; not redistributed. |

## Why these three document types

- **Legislation** - deep numbered hierarchy (Part > section > subsection), heavy
  cross-references ("section 75"), dated versions. Tests structure-aware chunking,
  keyword/hybrid retrieval on exact references, and time-aware retrieval.
- **HMRC manuals** - plain-English guidance pages with page IDs (e.g. DMBM657010)
  and a contents tree. Tests a different chunking choice from statute.
- **Contracts (CUAD)** - long, loosely structured commercial agreements with
  expert-labelled clause spans. Provides gold labels for Recall@k / MRR.
