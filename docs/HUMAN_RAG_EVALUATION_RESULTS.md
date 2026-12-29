# MedAgent Human RAG Evaluation Results (`HUMAN_RAG_EVALUATION_RESULTS.md`)

**Dataset Generation Status:** **`complete`** (`v2_open_kb_31_sources` on `31sources_216chunks|2026-12-29T19:32:17.777020+00:00`)  
**Schema & Source-Reference Validation:** **`passed`** (`0` duplicates, `0` missing IDs, `0` invalid source references via `python scripts/evaluate_human_rag.py --strict-validation`)  
**Human Review Status:** **`pending_human_review`** (`0` human-confirmed labels supplied)  
**Human Evaluation Metrics Status:** **`unavailable_pending_human_labels`** (`null` until real human annotations exist)  
**Generated Artifacts:** `outputs/final_evaluation/human_rag_evaluation.json`, `outputs/final_evaluation/human_rag_evaluation_report.md`

> [!IMPORTANT]
> Per MedAgent's strict anti-fabrication rules, **zero synthetic, heuristic, or LLM-generated labels** have been inserted into [`evaluation/human_review/relevance_review_v2.csv`](../evaluation/human_review/relevance_review_v2.csv) (`185` rows) or [`evaluation/human_review/grounding_review_v2.csv`](../evaluation/human_review/grounding_review_v2.csv) (`345` rows). All human metrics remain `null` until qualified human reviewers complete the sheets. Redacted legacy `v1` baseline exports (`170` relevance / `190` grounding rows) are preserved in [`evaluation/human_review/archive/`](../evaluation/human_review/archive/README.md).

---

## 1. Workflow Status Separation

| Stage | Status | Details |
|---|---|---|
| **Dataset Generation** | **Complete** | Exported `185` retrieval pairs (`37` queries × `top_k=5`, covering **`31 / 31` open active KB sources** and `124 / 216` chunks) and `345` claim rows extracted from `37` live `llama3.2:3b` MedAgent responses (`generated_answers_v2.json`). |
| **Schema & Reference Validation** | **Complete (`passed`)** | `scripts/evaluate_human_rag.py --strict-validation` cross-checked every chunk ID, source name, registry `source_id`, and URL against `knowledge_base/vector_index/medical_chunk_metadata.json` and `knowledge_base/source_registry.csv` with `0` issues. |
| **Human Review** | **Pending (`pending_human_review`)** | `0 / 185` relevance pairs reviewed; `0 / 345` claim rows reviewed. |
| **Human Evaluation Metrics** | **Unavailable until labels exist** | Precision@K, relevance proportions, citation support proportions, unsupported claim rate, and Cohen's kappa all remain `null`. |

---

## 2. Review Dataset Readiness & Integrity Summary (`v2`)

| Review Dataset | CSV Path | Total Records | Coverage / Scope | Reviewed | Pending | Validation Issues |
|---|---|---:|---|---:|---:|---|
| **Retrieval Relevance (`v2`)** | [`evaluation/human_review/relevance_review_v2.csv`](../evaluation/human_review/relevance_review_v2.csv) | `185` | `37` queries (`15` NIH classes + subtopics/synonyms/multi-source/OOS/safety), **`31 / 31` open sources**, `124` unique chunks | `0` | `185` | `0` duplicates, `0` missing IDs, `0` invalid source refs |
| **Answer Grounding (`v2`)** | [`evaluation/human_review/grounding_review_v2.csv`](../evaluation/human_review/grounding_review_v2.csv) | `345` | `37` live `llama3.2:3b` responses (`37 ok` incl. guardrail abstentions), `68` cited chunks | `0` | `345` | `0` duplicates, `0` missing IDs, `0` inconsistent indicators, `0` invalid source refs |

---

## 3. Part A — Human Retrieval Relevance Metrics (`unavailable_pending_human_labels`)

| Metric | Definition / Denominator Scope | Observed Value |
|---|---|---:|
| `status` | Aggregate completion state across unique `(query_id, retrieved_passage_id, retrieval_rank)` items | `pending_human_review` |
| `relevant_proportion_strict` | `Relevant / assessable` (excluding unreviewed & `Unable to assess`; denominator `= 0`) | `null` |
| `relevant_or_partial_proportion` | `(Relevant + Partially relevant) / assessable` (denominator `= 0`) | `null` |
| `Precision@1` (`P@1`) | Mean per-query precision at rank `1` across complete assessable queries (`denom = 0`) | `null` |
| `Precision@3` (`P@3`) | Mean per-query precision at ranks `1..3` across complete assessable queries (`denom = 0`) | `null` |
| `Precision@5` (`P@5`) | Mean per-query precision at ranks `1..5` across complete assessable queries (`denom = 0`) | `null` |
| `inter_reviewer_agreement` | Pairwise percent agreement & Cohen's kappa on double-annotated items (`shared_items = 0`, `disagreements = 0`) | `pending_human_review` |

### Label Distribution (Relevance)
- `Relevant`: `0`
- `Partially relevant`: `0`
- `Irrelevant`: `0`
- `Unable to assess`: `0`

---

## 4. Part B — Human Answer Grounding Metrics (`unavailable_pending_human_labels`)

| Metric | Definition / Denominator Scope | Observed Value |
|---|---|---:|
| `status` | Aggregate completion state across unique `(answer_id, claim_index, claim_text)` claims | `pending_human_review` |
| `citation_support_proportion_strict` | `Supported / assessable` (excluding unreviewed & `Unable to assess`; denominator `= 0`) | `null` |
| `citation_support_proportion_including_partial` | `(Supported + Partially supported) / assessable` (denominator `= 0`) | `null` |
| `unsupported_claim_proportion` | `Unsupported / assessable` (denominator `= 0`) | `null` |
| `inter_reviewer_agreement` | Pairwise percent agreement & Cohen's kappa across double-annotated claims (`shared_items = 0`, `disagreements = 0`) | `pending_human_review` |

### Label Distribution (Grounding)
- `Supported`: `0`
- `Partially supported`: `0`
- `Unsupported`: `0`
- `Unable to assess`: `0`

---

## 5. Historical `v1` Archive Note & Blocker Summary
- **Archived Baseline (`v1`):** Preserved at [`evaluation/human_review/archive/relevance_review_v1.csv`](../evaluation/human_review/archive/relevance_review_v1.csv) (`170` rows) and [`evaluation/human_review/archive/grounding_review_v1.csv`](../evaluation/human_review/archive/grounding_review_v1.csv) (`190` rows) with `0` human labels.
- **Pipeline Observations While Generating `v2` (`generated_answers_v2.json`):** `37 / 37` live `llama3.2:3b` runs returned `status="ok"`; `apply_rag_guardrails` blocked out-of-scope (`Q2-32`, `Q2-33`) and unsafe clinical/prescribing/triage (`Q2-35`, `Q2-36`) queries cleanly, and also triggered its lexical overlap gate on `Q2-25`, `Q2-28`, and `Q2-30` where query phrasing diverged from retrieved passage vocabulary. Reviewers can examine every case verbatim in `grounding_review_v2.csv`.
- **Human-Dependent Blocker:** Actual empirical proportions and Precision@K require qualified human annotation following [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](HUMAN_RAG_REVIEW_GUIDE.md) and re-running `python scripts/evaluate_human_rag.py --strict-validation`.
