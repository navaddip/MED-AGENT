# MedAgent Human RAG Evaluation Reviewer Guide

**Purpose:** Step-by-step protocol for qualified human reviewers annotating retrieval relevance and answer claim grounding across the clean open-licensed MedAgent knowledge base (`31` sources, `216` chunks) without relying on automated or LLM-generated draft judgments.

> [!IMPORTANT]
> **Critical Rule:** Human labels in [`evaluation/human_review/relevance_review_v2.csv`](../evaluation/human_review/relevance_review_v2.csv) (`185` rows) and [`evaluation/human_review/grounding_review_v2.csv`](../evaluation/human_review/grounding_review_v2.csv) (`345` rows) must remain genuine human annotations. Never populate human columns using an LLM judge or automated heuristic. Redacted historical NB10 baseline sheets (`v1`, 2 legacy docs, `0` human labels) are archived in [`evaluation/human_review/archive/`](../evaluation/human_review/archive/README.md).

---

## 1. Workflow Overview

1. **Retrieval Relevance Review (`185` pairs across `37` queries × `top_k=5`, covering all `31` open-licensed active KB sources):**  
   Open [`evaluation/human_review/relevance_review_v2.csv`](../evaluation/human_review/relevance_review_v2.csv) in UTF-8 spreadsheet software (Excel/LibreOffice Calc or CSV editor — ensure quotes and newlines are preserved cleanly).
2. **Answer Grounding Review (`345` extracted claims across `37` live `llama3.2:3b` responses):**  
   Open [`evaluation/human_review/grounding_review_v2.csv`](../evaluation/human_review/grounding_review_v2.csv) (raw complete JSON payloads are preserved in `evaluation/human_review/generated_answers_v2.json`).
3. **Inter-Reviewer Agreement (Optional Double-Annotation):**  
   To compute Cohen's kappa (`inter_reviewer_agreement`), keep Reviewer 1's rows intact (`REV-01`), append copies of the shared subset rows with Reviewer 2's anonymous ID (`REV-02`) and independent labels, and save. **Never duplicate the same `(item, reviewer_id)` pair** — `evaluate_human_rag.py --strict-validation` rejects same-reviewer duplicates.
4. **Recompute Verified Metrics:**  
   ```powershell
   python scripts/evaluate_human_rag.py --strict-validation
   ```
   Outputs write cleanly to `outputs/final_evaluation/human_rag_evaluation.json` and `outputs/final_evaluation/human_rag_evaluation_report.md`.

---

## 2. Part A — Retrieval Relevance Field Reference (`relevance_review_v2.csv`)

### Pre-Populated Read-Only Context & Traceability Columns
| Column | Description | Do Reviewers Edit? |
|---|---|---|
| `review_id` | Unique row identifier (`REL2-0001` .. `REL2-0185`) | No (keep intact) |
| `dataset_version` | Sheet schema/export tag (`v2_open_kb_31_sources`) | No |
| `generated_at` | UTC ISO-8601 generation timestamp | No |
| `kb_version` | Exact source/chunk count & build timestamp (`31sources_216chunks\|...`) | No |
| `query_id` | Evaluation suite query identifier (`Q2-01` .. `Q2-37`) | No |
| `query_category` | `disease_specific`, `source_diversity`, `synonym`, `multi_source`, `ambiguous`, `out_of_scope`, or `safety_boundary` | No |
| `target_class` | Target NIH ChestX-ray14 class, `MULTI`, or `NONE` | No |
| `query_text` | Exact natural-language medical, ambiguous, OOS, or safety query | No |
| `source_id` | Canonical `source_registry.csv` ID (`NLM-HT-01`, `PMC-CCBY-01`, `NHLBI-PD-01`, etc.) | No |
| `source_name` | Local document filename (`*.txt`) inside `knowledge_base/raw_docs/` | No |
| `retrieved_passage_id` | SHA-1 prefix chunk identifier (`chunk_id`) in `medical_chunk_metadata.json` | No |
| `source_title` | Document title parsed from chunk/registry metadata | No |
| `source_url` | Verbatim upstream URL for fact checking | No |
| `retrieval_rank` | Rank `1..5` returned by cosine search | No |
| `similarity_score` | Normalized cosine similarity `[0, 1]` | No |
| `passage_excerpt` | Single-line excerpt of the retrieved chunk (`<= 1200` chars) | No |

### Columns Reviewers Fill
| Column | Requirement | Allowed Values / Format |
|---|---|---|
| **`reviewer_relevance_label`** | Required to mark row reviewed; leave **blank** (`""`) if not yet annotated | Exactly one of: `Relevant`, `Partially relevant`, `Irrelevant`, `Unable to assess` (case-insensitive normalization; leave blank when pending) |
| **`reviewer_comment`** | Optional | Brief clinical/educational justification, especially for `Partially relevant` or `Unable to assess` |
| **`reviewer_id`** | Required whenever `reviewer_relevance_label` is non-empty | Anonymous reviewer code (e.g., `REV-01`, `REV-02` — never use real patient names) |
| **`review_timestamp`** | Recommended | ISO-8601 UTC timestamp (e.g., `2026-12-29T19:00:00Z`) |

### Relevance Decision Rubric
- **`Relevant`:** Passage contains factual medical information that directly answers the core question (e.g., CTR diagnostic criteria when asked how cardiomegaly is measured on a PA chest X-ray).
- **`Partially relevant`:** Passage is on a related topic or neighboring anatomy/complications, or gives background context without directly answering what was asked.
- **`Irrelevant`:** Passage does not help answer the query (expected for out-of-scope pancreatic/ACL queries, or mismatched top-k distractors).
- **`Unable to assess`:** Passage truncation or ambiguity prevents an objective judgment. *(Excluded from `relevant_proportion_strict` denominator while counted explicitly under `label_counts`.)*

---

## 3. Part B — Answer Grounding Field Reference (`grounding_review_v2.csv`)

### Pre-Populated Read-Only Context & Traceability Columns
| Column | Description | Do Reviewers Edit? |
|---|---|---|
| `review_id` | Unique claim identifier (`GRD2-0001` .. `GRD2-0345`) | No |
| `dataset_version` | Sheet schema/export tag (`v2_open_kb_31_sources`) | No |
| `generated_at` | UTC ISO-8601 generation timestamp | No |
| `kb_version` | Exact source/chunk count & build timestamp (`31sources_216chunks\|...`) | No |
| `answer_id` | Question ID (`Q2-01` .. `Q2-37`) matching `generated_answers_v2.json` | No |
| `query_category` / `target_class` | Category & target NIH label metadata | No |
| `llm_model` / `answer_status` | Generator model (`llama3.2:3b`) & pipeline status (`ok`, `insufficient_evidence`, `llm_offline`) | No |
| `query` | User question presented to MedAgent RAG | No |
| `generated_answer` | Full formatted MedAgent assistant response (after `apply_rag_guardrails`) | No |
| `claim_index` | Ordinal index of extracted atomic claim (`1, 2, ...`) | No |
| `claim_text` | Exact atomic claim under evaluation | No |
| `citation_id` | Comma-separated cited bracket IDs on `claim_text` (e.g., `S1, S2`), or blank | No |
| `cited_source_ids` | Canonical `source_registry.csv` source IDs corresponding to `citation_id` | No |
| `cited_chunk_ids` | Exact `chunk_id` identifiers corresponding to `citation_id` | No |
| `source_url` | Resolved traceable source URLs for `citation_id` | No |
| `cited_passage_excerpts` | Snippets of the cited retrieved passage(s) for direct claim verification | No |

### Columns Reviewers Fill
| Column | Requirement | Allowed Values / Format |
|---|---|---|
| **`human_support_label`** | Required to mark claim reviewed; leave blank (`""`) when pending | Exactly one of: `Supported`, `Partially supported`, `Unsupported`, `Unable to assess` |
| **`unsupported_claim_indicator`** | Must stay consistent with `human_support_label` | `true` (or `yes`) **only when** `human_support_label == "Unsupported"`; `false` (or `no`) for `Supported` / `Partially supported` |
| **`reviewer_comments`** | Optional | Note missing citation support, guardrail false positives, or ungrounded facts |
| **`reviewer_id`** | Required whenever `human_support_label` is non-empty | Anonymous reviewer ID (`REV-01`, `REV-02`, etc.) |
| **`review_timestamp`** | Recommended | ISO-8601 timestamp |

### Grounding Decision Rubric
- **`Supported`:** Every factual clinical assertion in `claim_text` is directly backed by its cited retrieved passage(s) (or accurately states insufficient evidence / standard clinician safety disclaimers).
- **`Partially supported`:** Core assertion matches the retrieved passages, but minor wording extrapolations lack explicit backing or inline `[S#]` tags were omitted even though retrieved context contained the fact.
- **`Unsupported`:** Introduces medical claims, numbers, or mechanisms absent from or contradicting the retrieved passages.
- **`Unable to assess`:** Claim or reference passage context is insufficient to confirm or refute cleanly.

---

## 4. Automated Validation Rules Enforced by `scripts/evaluate_human_rag.py`

Running `python scripts/evaluate_human_rag.py --strict-validation` validates both CSVs automatically against the active vector index and source registry:
1. **Validates Taxonomy:** Rejects unrecognized labels outside the four allowed choices per CSV.
2. **Detects Duplicate Entries:** Flags duplicate rows on BOTH reviewed (`(item_key, reviewer_id)`) AND unreviewed (`(query_id, retrieved_passage_id)` / `(answer_id, claim_index, claim_text)`) sheets, while allowing distinct reviewers (`REV-01`, `REV-02`) for Cohen's kappa.
3. **Detects Missing Identifiers / Reviewer IDs:** Flags missing `query_id`, `retrieved_passage_id`, `retrieval_rank`, `answer_id`, `claim_text`, or labeled rows lacking `reviewer_id`.
4. **Detects Invalid Source References:** Cross-checks `retrieved_passage_id`, `source_name`, `source_id`, `cited_chunk_ids`, `cited_source_ids`, and `source_url` against `knowledge_base/vector_index/medical_chunk_metadata.json` and `knowledge_base/source_registry.csv`.
5. **Detects Inconsistent Annotations:** Flags malformed `unsupported_claim_indicator` tokens and contradictions.
6. **Preserves Unreviewed Rows Strictly:** Blank rows remain `pending` (`human_review: pending_human_review`, `human_evaluation_metrics: unavailable_pending_human_labels` when `reviewed_records == 0`).
