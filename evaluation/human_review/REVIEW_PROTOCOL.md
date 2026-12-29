# MedAgent Human RAG Evaluation Protocol

This directory stores versioned human annotation templates and review exports for retrieval relevance and answer grounding. **Never pre-fill or fabricate labels with LLM or heuristic judgments.**

Active `v2` spreadsheets cover the **33-source / 227-chunk** active knowledge base across **37 diverse queries** (all 15 NIH ChestX-ray14 classes, source-diversity clinical subtopics, radiographic synonyms, ambiguous/multi-source prompts, out-of-scope questions, and safety boundaries). Historical NB10 baseline files (`170` / `190` rows over 2 starter docs) are preserved untouched in [`archive/`](archive/README.md).

## 1. Retrieval Relevance Review (`relevance_review_v2.csv`)
Each row (`REL2-0001`..`REL2-0185`) represents one `(query, retrieved passage)` pair locked to `kb_version = 33sources_227chunks|2026-12-29T13:25:00.148638+00:00` with full traceability (`dataset_version`, `generated_at`, `kb_version`, `source_id`, `source_name`, `retrieved_passage_id`, `source_url`, `passage_excerpt`).

Allowed values for `reviewer_relevance_label`:
- `Relevant` — Passage directly addresses the target clinical/educational question or provides key facts needed to answer it accurately.
- `Partially relevant` — Passage touches a related topic or provides background context but does not directly answer the specific question.
- `Irrelevant` — Passage does not help answer the question (expected for out-of-scope queries).
- `Unable to assess` — Passage text is ambiguous, cut off, or requires additional clinical context to judge.

Fill `reviewer_relevance_label`, optional `reviewer_comment`, anonymous `reviewer_id` (e.g., `REV-01`, `REV-02`), and ISO-8601 `review_timestamp`. For multi-reviewer inter-annotator agreement (Cohen's kappa), append duplicate rows with a distinct `reviewer_id`.

## 2. Answer Grounding Review (`grounding_review_v2.csv`)
Each row (`GRD2-0001`..`GRD2-0361`) represents one atomic claim extracted from live `llama3.2:3b` MedAgent responses (`generated_answers_v2.json`), paired with `citation_id`, `cited_source_ids`, `cited_chunk_ids`, `source_url`, and `cited_passage_excerpts`.

Allowed values for `human_support_label`:
- `Supported` — Claim is fully and faithfully backed by the cited retrieved passage(s).
- `Partially supported` — Main point matches retrieved passage(s), but minor wording or scope extrapolations lack explicit backing.
- `Unsupported` — Claim contradicts or introduces medical assertions absent from the cited passage(s).
- `Unable to assess` — Insufficient context to confirm or refute the claim.

Set `unsupported_claim_indicator` to `true` when `human_support_label` is `Unsupported` and `false` otherwise.

## 3. Regenerating & Recomputing Official Metrics
- Regenerate relevance dataset + retrieval snapshot (`--mode active-kb` default):
  ```powershell
  python scripts/prepare_relevance_review.py
  ```
- Regenerate live Ollama answers + grounding review dataset:
  ```powershell
  python scripts/prepare_grounding_review.py
  ```
- Validate schema + source references and compute human metrics:
  ```powershell
  python scripts/evaluate_human_rag.py --strict-validation
  ```
Outputs write to `outputs/final_evaluation/human_rag_evaluation.json` and `outputs/final_evaluation/human_rag_evaluation_report.md`. While zero human labels exist, both outputs report `human_review: pending_human_review` and `human_evaluation_metrics: unavailable_pending_human_labels`.
