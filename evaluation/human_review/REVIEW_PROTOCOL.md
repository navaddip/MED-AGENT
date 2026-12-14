# MedAgent Human RAG Evaluation Protocol

This directory stores versioned human annotation templates and review exports for retrieval relevance and answer grounding. **Never pre-fill or fabricate labels with LLM or heuristic judgments.**

## 1. Retrieval Relevance Review (`relevance_review_v1.csv`)
Each row represents one `(query, retrieved passage)` pair from the RAG evaluation suite.
Allowed values for `reviewer_relevance_label`:
- `Relevant` — Passage directly addresses the target clinical/educational question or provides key facts needed to answer it accurately.
- `Partially relevant` — Passage touches a related topic or provides background context but does not directly answer the specific question.
- `Irrelevant` — Passage does not help answer the question (expected for out-of-scope queries).
- `Unable to assess` — Passage text is ambiguous, cut off, or requires additional clinical context to judge.

Fill `reviewer_relevance_label`, optional `reviewer_comment`, anonymous `reviewer_id` (e.g., `REV-01`, `REV-02`), and ISO-8601 `review_timestamp`. For multi-reviewer inter-annotator agreement (Cohen's kappa), append duplicate rows with the second `reviewer_id`.

## 2. Answer Grounding Review (`grounding_review_v1.csv`)
Each row represents one atomic claim extracted from a generated RAG response alongside its cited source IDs and URLs.
Allowed values for `human_support_label`:
- `Supported` — Claim is fully and faithfully backed by the cited retrieved passage(s).
- `Partially supported` — Main point matches retrieved passage(s), but minor wording or scope extrapolations lack explicit backing.
- `Unsupported` — Claim contradicts or introduces medical assertions absent from the cited passage(s).
- `Unable to assess` — Insufficient context to confirm or refute the claim.

Set `unsupported_claim_indicator` to `true` when `human_support_label` is `Unsupported` and `false` otherwise.

## 3. Recomputing Official Metrics
After reviewers save annotations:
```powershell
python scripts/evaluate_human_rag.py
```
Outputs are written to `outputs/final_evaluation/human_rag_evaluation.json` and `outputs/final_evaluation/human_rag_evaluation_report.md`. While zero human labels exist, both outputs report `status: pending_human_review`.
