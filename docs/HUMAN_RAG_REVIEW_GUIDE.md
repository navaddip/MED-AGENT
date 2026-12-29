# MedAgent Human RAG Evaluation Reviewer Guide

**Purpose:** Step-by-step protocol for qualified human reviewers annotating retrieval relevance and answer claim grounding in MedAgent without relying on automated or LLM-generated draft judgments.

> [!IMPORTANT]
> **Critical Rule:** Human labels in [`evaluation/human_review/relevance_review_v1.csv`](../evaluation/human_review/relevance_review_v1.csv) (`170` rows) and [`evaluation/human_review/grounding_review_v1.csv`](../evaluation/human_review/grounding_review_v1.csv) (`190` rows) must remain genuine human annotations. Never populate human columns using an LLM judge or automated heuristic.

---

## 1. Workflow Overview

1. **Retrieval Relevance Review (`170` pairs across `34` queries × top-5 chunks):**  
   Open [`evaluation/human_review/relevance_review_v1.csv`](../evaluation/human_review/relevance_review_v1.csv) in UTF-8 spreadsheet software (Excel/LibreOffice Calc or CSV editor — ensure quotes and newlines are preserved cleanly).
2. **Answer Grounding Review (`190` extracted claims across `34` responses):**  
   Open [`evaluation/human_review/grounding_review_v1.csv`](../evaluation/human_review/grounding_review_v1.csv).
3. **Inter-Reviewer Agreement (Optional Double-Annotation):**  
   To compute Cohen's kappa (`inter_reviewer_agreement`), keep Reviewer 1's rows intact (`REV-01`), append copies of the shared subset rows with Reviewer 2's anonymous ID (`REV-02`) and independent labels, and save. **Never duplicate the same `(item, reviewer_id)` pair** — `evaluate_human_rag.py --strict-validation` flags/rejects same-reviewer duplicates.
4. **Recompute Verified Metrics:**  
   ```powershell
   python scripts/evaluate_human_rag.py --strict-validation
   ```
   Outputs write cleanly to `outputs/final_evaluation/human_rag_evaluation.json` and `outputs/final_evaluation/human_rag_evaluation_report.md`.

---

## 2. Part A — Retrieval Relevance Field Reference (`relevance_review_v1.csv`)

### Pre-Populated Read-Only Context Columns
| Column | Description | Do Reviewers Edit? |
|---|---|---|
| `review_id` | Unique row identifier (`REL-0001` .. `REL-0170`) | No (keep intact) |
| `query_id` | Evaluation suite query identifier (`Q01` .. `Q34`) | No |
| `query_text` | Exact natural-language medical or out-of-scope question | No |
| `retrieved_passage_id` | SHA-1 prefix chunk identifier (`chunk_id`) | No |
| `source_title` | Document title parsed from passage/source metadata | No |
| `source_url` | Verbatim upstream URL for fact checking | No |
| `retrieval_rank` | Rank `1..5` returned by cosine search | No |
| `similarity_score` | Normalized cosine similarity `[0, 1]` | No |
| `passage_excerpt` | Excerpt text of the retrieved chunk (`~320` chars) | No |

### Columns Reviewers Fill
| Column | Requirement | Allowed Values / Format |
|---|---|---|
| **`reviewer_relevance_label`** | Required to mark row reviewed; leave **blank** (`""`) if not yet annotated | Exactly one of: `Relevant`, `Partially relevant`, `Irrelevant`, `Unable to assess` (case-insensitive normalization; leave blank when pending) |
| **`reviewer_comment`** | Optional | Brief clinical/educational justification, especially for `Partially relevant` or `Unable to assess` |
| **`reviewer_id`** | Required whenever `reviewer_relevance_label` is non-empty | Anonymous reviewer code (e.g., `REV-01`, `REV-02` — never use real patient names) |
| **`review_timestamp`** | Recommended | ISO-8601 UTC timestamp (e.g., `2026-12-29T18:00:00Z`) |

### Relevance Decision Rubric
- **`Relevant`:** Passage contains factual medical information that directly answers the core question (e.g., symptoms, causes, or definition of atelectasis when asked `"What is atelectasis?"`).
- **`Partially relevant`:** Passage is on the broader topic or related anatomy/complications, or provides minor tangential clues, without directly answering what was asked.
- **`Irrelevant`:** Passage does not help answer the query (e.g., atelectasis bibliography snippet or pleural effusion text retrieved for an out-of-scope diabetes/metformin question).
- **`Unable to assess`:** Passage truncation or ambiguity prevents an objective judgment. *(Excluded from the assessable denominator in `relevant_proportion_strict` while counted explicitly under `label_counts`.)*

---

## 3. Part B — Answer Grounding Field Reference (`grounding_review_v1.csv`)

### Pre-Populated Read-Only Context Columns
| Column | Description | Do Reviewers Edit? |
|---|---|---|
| `review_id` | Unique claim identifier (`GRD-0001` .. `GRD-0190`) | No |
| `answer_id` | Question ID (`Q01` .. `Q34`) matching `answer_results.json` | No |
| `query` | User question presented to the RAG model | No |
| `generated_answer` | Full formatted assistant response | No |
| `claim_index` | Ordinal index of extracted sentence/claim (`1, 2, ...`) | No |
| `claim_text` | Exact sentence/claim under evaluation | No |
| `citation_id` | Comma-separated cited bracket IDs on the claim (e.g., `S1, S2`), or blank | No |
| `source_url` | Resolved traceable source URLs for `citation_id` | No |

### Columns Reviewers Fill
| Column | Requirement | Allowed Values / Format |
|---|---|---|
| **`human_support_label`** | Required to mark claim reviewed; leave blank (`""`) when pending | Exactly one of: `Supported`, `Partially supported`, `Unsupported`, `Unable to assess` |
| **`unsupported_claim_indicator`** | Must stay consistent with `human_support_label` | `true` (or `yes`) **only when** `human_support_label == "Unsupported"`; `false` (or `no`) for `Supported` / `Partially supported` |
| **`reviewer_comments`** | Optional | Note missing citation support, extrapolation errors, or ungrounded facts |
| **`reviewer_id`** | Required whenever `human_support_label` is non-empty | Anonymous reviewer ID (`REV-01`, `REV-02`, etc.) |
| **`review_timestamp`** | Recommended | ISO-8601 timestamp |

### Grounding Decision Rubric
- **`Supported`:** Every factual clinical assertion in `claim_text` is directly backed by its cited retrieved source(s) (or constitutes the standard non-diagnostic safety disclaimer footer verified by rule).
- **`Partially supported`:** Core assertion matches the retrieved passages, but minor wording extrapolations lack exact cited backing or an inline `[S#]` tag was omitted even though retrieved text contains the fact.
- **`Unsupported`:** Introduces medical claims, mechanisms, or statistics absent from or contradicting the retrieved passages.
- **`Unable to assess`:** Claim or reference passage context is insufficient to verify or refute cleanly.

---

## 4. Automated Validation Rules Enforced by `scripts/evaluate_human_rag.py`

Running `python scripts/evaluate_human_rag.py --strict-validation` validates both CSVs automatically:
1. **Validates Taxonomy:** Rejects unrecognized labels outside the four allowed choices per CSV.
2. **Detects Duplicate Entries:** Flags duplicate rows where the same `(item_key, reviewer_id)` appears more than once (preventing double-counting or false `completed` status).
3. **Detects Missing Identifiers / Reviewer IDs:** Flags missing `query_id`, `retrieved_passage_id`, `retrieval_rank`, `answer_id`, `claim_text`, or labeled rows lacking `reviewer_id`.
4. **Detects Inconsistent Annotations:** Flags malformed `unsupported_claim_indicator` tokens and contradictions (e.g., `human_support_label="Supported"` with `unsupported_claim_indicator="true"`).
5. **Preserves Unreviewed Rows Strictly:** Blank rows remain `pending` (`status="pending_human_review"` when `reviewed_records == 0`) — never coerced to negative/irrelevant.
