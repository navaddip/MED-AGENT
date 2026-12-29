# MedAgent Human RAG Evaluation Results (`HUMAN_RAG_EVALUATION_RESULTS.md`)

**Evaluation Status:** **`pending_human_review`** (`0` human-confirmed labels supplied)  
**Latest Automated Audit Run:** Re-verified cleanly via `python scripts/evaluate_human_rag.py --strict-validation`  
**Generated Artifacts:** `outputs/final_evaluation/human_rag_evaluation.json`, `outputs/final_evaluation/human_rag_evaluation_report.md`

> [!IMPORTANT]
> Per MedAgent's strict anti-fabrication rules, **zero synthetic, heuristic, or LLM-generated labels** have been inserted into the human annotation columns. All human metrics below remain `null` / `Pending` until qualified human reviewers complete [`evaluation/human_review/relevance_review_v1.csv`](../evaluation/human_review/relevance_review_v1.csv) and [`evaluation/human_review/grounding_review_v1.csv`](../evaluation/human_review/grounding_review_v1.csv). *(Unconfirmed agent-drafted diagnostics exist separately in `outputs/rag_quality/` from Notebook 10 strictly as provisional pipeline telemetry and are excluded here.)*

---

## 1. Review Dataset Readiness & Integrity Summary

| Review Dataset | CSV Path | Total Records | Unique Items / Groups | Reviewed | Pending | Validation Issues |
|---|---|---:|---:|---:|---:|---|
| **Retrieval Relevance** | [`evaluation/human_review/relevance_review_v1.csv`](../evaluation/human_review/relevance_review_v1.csv) | `170` | `170` query-passage pairs (`34` queries × `top_k=5`) | `0` | `170` | `0` duplicates, `0` missing IDs, `0` missing reviewers |
| **Answer Grounding** | [`evaluation/human_review/grounding_review_v1.csv`](../evaluation/human_review/grounding_review_v1.csv) | `190` | `190` extracted claims (`34` generated responses) | `0` | `190` | `0` duplicates, `0` missing IDs, `0` missing reviewers, `0` inconsistent indicators |

---

## 2. Part A — Human Retrieval Relevance Metrics (`pending_human_review`)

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

## 3. Part B — Human Answer Grounding Metrics (`pending_human_review`)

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

## 4. Metric Verification & Blocker Summary
- **Formula & Validation Logic Verified via [`tests/test_human_rag_evaluation.py`](../tests/test_human_rag_evaluation.py):** Synthetic test fixtures confirm strict rejection of invalid labels, exclusion of `Unable to assess` and unreviewed rows from metric denominators, duplicate same-reviewer suppression, missing ID / missing `reviewer_id` flagging, inconsistent `unsupported_claim_indicator` checks, per-item disagreement listings, and exact Cohen's kappa computation.
- **Human-Dependent Blocker:** Actual empirical values depend on manual completion of both CSVs following [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](HUMAN_RAG_REVIEW_GUIDE.md), followed by re-running `python scripts/evaluate_human_rag.py --strict-validation`.
