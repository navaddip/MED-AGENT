# MedAgent Content Governance Audit & Restricted Material Cleanup (`docs/CONTENT_GOVERNANCE_AUDIT.md`)

**Audit & Cleanup Date:** 2026-12-29  
**Scope:** Phase 6 remediation of copyrighted third-party A.D.A.M., Inc. / Ebix MedlinePlus Medical Encyclopedia (`/ency/`) files and derived artifacts across `C:\Users\HP\MED-AGENT`.

---

## 1. Restricted Material Identified

Two starter prototype text documents fetched early from `medlineplus.gov/ency/` carried A.D.A.M., Inc. / Ebix copyright restrictions prohibiting redistribution or derivative commercial/AI redistribution without written consent:

| Legacy Identifier | Path Removed From Working Tree | Upstream URL | Copyright / Term |
|---|---|---|---|
| `LEGACY-ENCY-01` | `knowledge_base/raw_docs/atelectasis_medlineplus.txt` | `https://medlineplus.gov/ency/article/000065.htm` | Copyrighted by A.D.A.M., Inc. / Ebix |
| `LEGACY-ENCY-02` | `knowledge_base/raw_docs/pleural_effusion_medlineplus.txt` | `https://medlineplus.gov/ency/article/000086.htm` | Copyrighted by A.D.A.M., Inc. / Ebix |

---

## 2. Cleanup Actions Completed on Current Repository Tree

1. **Raw Files Deleted:** Removed `knowledge_base/raw_docs/atelectasis_medlineplus.txt` and `knowledge_base/raw_docs/pleural_effusion_medlineplus.txt`.
2. **Tracked Restricted Index Snapshot Deleted:** Removed tracked `knowledge_base/backups/vector_index_baseline/` (`index_config.json`, `medical_chunk_metadata.json`, `medical_embeddings.npy` — derived directly from the 11 starter `/ency/` chunks).
3. **Source Registry Cleaned:** Removed `LEGACY-ENCY-01` and `LEGACY-ENCY-02` rows from [`knowledge_base/source_registry.csv`](../knowledge_base/source_registry.csv) (`60` verified open-corpus rows across `31` unique documents remain) and updated [`scripts/fetch_nlm_health_topics.py`](../scripts/fetch_nlm_health_topics.py) so `LEGACY_SPECS = []` will never re-insert them.
4. **Open Knowledge Base Rebuilt (`31` Sources / `216` Chunks):** Executed `python scripts/rebuild_knowledge_index.py --no-backup` with cached `BAAI/bge-small-en-v1.5`, producing a clean `(216, 384)` L2-normalized index and updated `knowledge_base/processed/` (`0` `/ency/` strings, `min_norm=1.0`, `max_norm=1.0`).
5. **Sample Report, Frontend Tests & Governance Tests Cleaned:**
   - Regenerated [`docs/sample_reports/sample_synthetic_phantom_report.json`](sample_reports/sample_synthetic_phantom_report.json) against the `31`-source open KB (`pleural_disorders_nlm_topic.txt` instead of `/ency/`).
   - Updated [`frontend/src/__tests__/App.test.jsx`](../frontend/src/__tests__/App.test.jsx) mock fixtures to reference public-domain NLM files and `216` chunks.
   - Updated [`tests/test_governance_and_artifacts.py`](../tests/test_governance_and_artifacts.py) to enforce **0** `LEGACY-ENCY` / `/ency/` URLs or restricted files in active `source_registry.csv`, `raw_docs/`, `processed/`, `vector_index/`, and sample reports.
6. **Historical Notebook Outputs & `v1` Archive Text Redacted:**
   - Scrubbed retrieved `/ency/` prose outputs inside `notebooks/01`, `02`, `04`, `05`, `06`, `07`, `08`, and `09` cleanly to archival notices (`0` copyrighted encyclopedia prose blocks remaining in cell outputs).
   - Replaced verbatim copyrighted passage excerpts & `/ency/` URLs inside `evaluation/human_review/archive/relevance_review_v1.csv` (`170` rows) and `grounding_review_v1.csv` (`190` rows) with explicit archival placeholders while preserving row structure and zero human labels.
   - Synchronized active `evaluation/human_review/` (`v2`) exports (`relevance_review_v2.csv`, `grounding_review_v2.csv`) with the **`31`-source / `216`-chunk** open KB and live `llama3.2:3b` generation.
7. **Remaining Clean Open Sources Retained:** `20` U.S. Gov NLM MedlinePlus Health Topics XML (`17 U.S.C. § 105`), `2` NHLBI guides (`17 U.S.C. § 105`), `1` NCI PDQ patient summary (text free of copyright), `7` pure `CC BY 2.0/4.0` PubMed Central excerpts (`PMC5579422`, `PMC13051549`, `PMC2553409`, `PMC6612134`, `PMC6024675`, `PMC4938621`, `PMC13045688`), and `1` MIT project educational note (`no_finding_educational_note.txt`).

---

## 3. Git History Disclosure & Owner-Gated Rewrite Procedure

> [!WARNING]
> **Critical Honesty Rule:** Deleting files from the current working tree / latest commit removes them from `HEAD` and fresh checkouts, **NOT** from existing Git history. Earlier commits (`cd42ea8` initial project commit and `5bc9b55` KB expansion commit on `main`) still contain historical blobs for `atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`, and `vector_index_baseline/` until Git history is explicitly rewritten and force-pushed by the repository owner.

### Why History Was Not Rewritten Automatically
Rewriting public Git history (`git filter-repo` + `git push --force`) is an irreversible operation affecting all clones/forks and requires explicit owner authorization. Per project safety rules, **history rewriting and force-pushing have NOT been executed**.

### Safe Owner Procedure (If Purging Historical Blobs From Remote GitHub)

1. **Create an immutable offline backup clone/tag before touching history:**
   ```powershell
   git clone --mirror https://github.com/navaddip/MED-AGENT.git ..\MED-AGENT-history-backup.git
   ```
2. **Verify `git-filter-repo` is installed (`pip install git-filter-repo`) and rewrite on a temporary clean mirror:**
   ```powershell
   git clone --no-local . ..\MED-AGENT-clean-rewrite
   cd ..\MED-AGENT-clean-rewrite
   git filter-repo --invert-paths `
     --path knowledge_base/raw_docs/atelectasis_medlineplus.txt `
     --path knowledge_base/raw_docs/pleural_effusion_medlineplus.txt `
     --path knowledge_base/backups/vector_index_baseline `
     --force
   ```
3. **Verify zero legacy objects remain (`git log --all --stat -- '*medlineplus*'`), then re-add remote and force-push only with explicit owner approval:**
   ```powershell
   git remote add origin https://github.com/navaddip/MED-AGENT.git
   git push --force --all origin
   git push --force --tags origin
   ```
4. **Coordinate re-cloning:** Notify any collaborators to freshly clone `main` rather than rebasing old local branches containing the old history.
