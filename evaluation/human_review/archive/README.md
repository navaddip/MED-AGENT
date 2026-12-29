# Archived Human RAG Review Datasets (`v1` — Notebook 10 Baseline)

This archive preserves the original `v1` review spreadsheets untouched for auditability:

- `relevance_review_v1.csv` (`170` rows across `34` queries × `top_k=5`, referencing only the 2 starter `/ency/` documents `atelectasis_medlineplus.txt` and `pleural_effusion_medlineplus.txt`; `0` human labels).
- `grounding_review_v1.csv` (`190` extracted claims from NB10 starter answers; `0` human labels).

**Why archived:** The active MedAgent knowledge base was expanded beyond the 2 starter documents (`33` sources, `227` chunks in the Phase 2–3 index). Active review work should use [`../relevance_review_v2.csv`](../relevance_review_v2.csv) and [`../grounding_review_v2.csv`](../grounding_review_v2.csv).
