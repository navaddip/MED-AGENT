# MedAgent Medical Knowledge-Base Coverage & Open-Corpus Report

**Status:** Clean open-licensed corpus active (`31` documents, `216` chunks, `BAAI/bge-small-en-v1.5`, L2-normalized `384`-d vectors, **`0` restricted legacy `/ency/` files**)  
**Intermediate Backup (`v2`):** `74` chunks / `19` docs preserved locally in gitignored `knowledge_base/backups/vector_index_v2_74chunks/`.  
**Restricted Material Cleanup:** Two starter A.D.A.M./Ebix `/ency/` files (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`) and tracked `backups/vector_index_baseline/` were removed in Phase 6 (`docs/CONTENT_GOVERNANCE_AUDIT.md`).  
**Human Evaluation Boundary:** Automated source-tag retrieval metrics (`source_precision_at_5`, `source_hit_recall_at_5`, `source_mrr_at_5`) check ONLY whether retrieved filenames match curated expected documents. Human relevance and claim grounding remain **pending human review** (`0` confirmed labels; see [`HUMAN_RAG_EVALUATION_RESULTS.md`](HUMAN_RAG_EVALUATION_RESULTS.md)).

---

## 1. Phase 2 Expansion & Clean Open-Corpus Summary

Using official federal public-domain endpoints (`NLM MedlinePlus Health Topics XML`, `NIH/NHLBI`, `NIH/NCI PDQ`) and peer-reviewed `PubMed Central` Open Access XML articles verified programmatically to carry pure **`CC BY 2.0` or `CC BY 4.0`** licenses (zero `-NC` / `-ND` terms), all `15` labels of NIH ChestX-ray14 are backed by openly redistributable educational/clinical literature.

| Class Investigated | `v2` (`74` Chunks) | Active Open Corpus (`31` Docs / `216` Chunks) | Key Approved Open Sources | Honest Remaining Limitation |
|---|---|---|---|---|
| **Cardiomegaly** | Related topics only (`sim=0.7348`) | `direct_partial_depth` (`1` direct, `3` related, `26` chunks; top-1 `sim=0.7632`) | `cardiomegaly_ctr_radiography_pmc5579422.txt` (`CC BY 2.0`), `heart_failure_nlm_topic.txt`, `cardiomyopathy_nlm_topic.txt`, `heart_health_tests_nlm_topic.txt` | No standalone NLM MedlinePlus patient monograph titled *Cardiomegaly*; `PMC5579422` focuses on PA CXR CTR/TCD thresholds |
| **Consolidation** | **Miss** on `KB-Q03` | `direct_partial_depth` (`1` direct, `7` related, `60` chunks; **`KB-Q03` rank-5 hit**) | `consolidation_copd_pmc6024675.txt` (`CC BY 4.0`), `pneumonia_diagnosis_nhlbi_public_domain.txt`, `ards_nhlbi_public_domain.txt`, `pulmonary_edema_imaging_pmc13051549.txt` | Lacks a general non-COPD open monograph solely dedicated to lobar consolidation; edema essay (`0.7674`) ranks above COPD consolidation (`rank 5`) |
| **Edema** | General edema + HF only | `direct_coverage` (`2` direct, `3` related, `38` chunks; top-1 `sim=0.8027`) | `pulmonary_edema_imaging_pmc13051549.txt` (`CC BY 4.0`), `ards_nhlbi_public_domain.txt`, `respiratory_failure_nlm_topic.txt`, `edema_nlm_topic.txt` | `edema_nlm_topic.txt` (`1` chunk) focuses on peripheral swelling; pulmonary-specific imaging relies on `PMC13051549` & NHLBI ARDS |
| **Infiltration** | Related topics only | `related_coverage_only` (`0` direct, `9` related, `53` chunks; top-1 `sim=0.7390`) | `tuberculosis_nlm_topic.txt`, `sarcoidosis_nlm_topic.txt`, `pneumonia_diagnosis_nhlbi_public_domain.txt`, `ards_nhlbi_public_domain.txt` | `"Infiltration"` is a heterogeneous umbrella radiographic term rather than a single standalone patient disease entity |
| **Mass** | Oncology taxonomy only | `direct_partial_depth` (`1` direct, `5` related, `53` chunks; top-1 `sim=0.7463`) | `cxr_lung_cancer_nodule_mass_pmc13045688.txt` (`CC BY 4.0`), `solitary_pulmonary_nodule_pmc4938621.txt`, `lung_cancer_screening_pdq_nci.txt`, `sarcoidosis_nlm_topic.txt` | Benign/non-neoplastic lung mass differential is distributed across lung cancer screening, nodule (>30 mm), and granuloma texts |
| **Nodule** | Oncology taxonomy only (`sim=0.7015`) | `direct_coverage` (`2` direct, `5` related, `60` chunks; top-1 `sim=0.7784`) | `solitary_pulmonary_nodule_pmc4938621.txt` (`CC BY 4.0`), `cxr_lung_cancer_nodule_mass_pmc13045688.txt` (`CC BY 4.0`), `lung_cancer_screening_pdq_nci.txt` | Copyrighted Fleischner Society follow-up tables are excluded; open screening & nodule papers cover imaging management |
| **Pleural_Thickening** | Pleural/mesothelioma topics only | `direct_coverage` (`2` direct, `3` related, `49` chunks; top-1 `sim=0.8198`) | `diffuse_pleural_thickening_pmc2553409.txt` (`CC BY 2.0`), `pleural_thickening_cxr_screening_pmc6612134.txt` (`CC BY 4.0`), `asbestos_nlm_topic.txt` | Focused on asbestos-related diffuse thickening and apical cap screening; post-infectious fibrothorax appears in differential sections |

---

## 2. Full 15-Class Open Coverage Breakdown (`outputs/final_evaluation/knowledge_coverage_report.csv`)

- **Direct Multi-Source Coverage (`7` classes):** `Edema`, `Emphysema`, `Fibrosis`, `Nodule`, `Pleural_Thickening`, `Pneumonia`, `Pneumothorax`.
- **Direct Single-Source (`6` classes):** `Atelectasis`, `Cardiomegaly`, `Consolidation`, `Effusion`, `Hernia`, `Mass`.
- **Related Coverage Only (`1` class):** `Infiltration` (`0` direct standalone sources; `9` related pulmonary sources).
- **Non-Disease Educational Explanation (`1` label, strictly separated):** `No Finding` (`no_finding_educational_note.txt` + `xrays_and_imaging_nlm_topic.txt`; warns that negative model outputs do not rule out pathology).

| Class | Tier | Approved Sources (Direct / Related) | Restricted Legacy | Approved Chunks | Top-1 Source & Similarity (`216`-chunk Open Index) | Retrieval Status |
|---|---|---|---|---:|---|---|
| `Atelectasis` | `direct_partial_depth` | 1 (1 / 0) | 0 | 2 | `collapsed_lung_nlm_topic.txt` (`0.8127`) | `pass_direct_hit` |
| `Cardiomegaly` | `direct_partial_depth` | 4 (1 / 3) | 0 | 26 | `cardiomegaly_ctr_radiography_pmc5579422.txt` (`0.7632`) | `pass_direct_or_related_hit` |
| `Consolidation` | `direct_partial_depth` | 8 (1 / 7) | 0 | 60 | `pulmonary_edema_imaging_pmc13051549.txt` (`0.7674`) | `pass_direct_or_related_hit` |
| `Edema` | `direct_coverage` | 5 (2 / 3) | 0 | 38 | `pulmonary_edema_imaging_pmc13051549.txt` (`0.8027`) | `pass_direct_hit` |
| `Effusion` | `direct_partial_depth` | 2 (1 / 1) | 0 | 10 | `pleural_disorders_nlm_topic.txt` (`0.8252`) | `pass_direct_or_related_hit` |
| `Emphysema` | `direct_coverage` | 3 (2 / 1) | 0 | 22 | `emphysema_nlm_topic.txt` (`0.8133`) | `pass_direct_hit` |
| `Fibrosis` | `direct_coverage` | 2 (2 / 0) | 0 | 4 | `pulmonary_fibrosis_nlm_topic.txt` (`0.8005`) | `pass_direct_hit` |
| `Hernia` | `direct_partial_depth` | 1 (1 / 0) | 0 | 2 | `hiatal_hernia_nlm_topic.txt` (`0.7878`) | `pass_direct_hit` |
| `Infiltration` | `related_coverage_only` | 9 (0 / 9) | 0 | 53 | `pneumonia_diagnosis_nhlbi_public_domain.txt` (`0.7390`) | `related_proxy_hit` |
| `Mass` | `direct_partial_depth` | 6 (1 / 5) | 0 | 53 | `lung_cancer_screening_pdq_nci.txt` (`0.7463`) | `pass_direct_or_related_hit` |
| `No Finding` | `non_disease_explanation` | 2 (non-disease) | 0 | 5 | `no_finding_educational_note.txt` (`0.8920`) | `pass_educational` |
| `Nodule` | `direct_coverage` | 7 (2 / 5) | 0 | 60 | `solitary_pulmonary_nodule_pmc4938621.txt` (`0.7784`) | `pass_direct_hit` |
| `Pleural_Thickening` | `direct_coverage` | 5 (2 / 3) | 0 | 49 | `diffuse_pleural_thickening_pmc2553409.txt` (`0.8198`) | `pass_direct_hit` |
| `Pneumonia` | `direct_coverage` | 3 (2 / 1) | 0 | 25 | `pneumonia_diagnosis_nhlbi_public_domain.txt` (`0.8295`) | `pass_direct_hit` |
| `Pneumothorax` | `direct_coverage` | 2 (2 / 0) | 0 | 4 | `collapsed_lung_nlm_topic.txt` (`0.7938`) | `pass_direct_hit` |

---

## 3. Retrieval Regression Comparison (`74`-Chunk Intermediate vs `216`-Chunk Open Active Corpus)

Measured via `scripts/evaluate_kb_retrieval.py` (`outputs/final_evaluation/kb_retrieval_comparison.json`, `26` queries total, `22` with expected open curated source filenames):

| Metric | `v2` Intermediate (`74` Chunks, `19` Docs) | Active Open Corpus (`216` Chunks, `31` Open Docs) |
|---|---:|---:|
| **Source Precision@5** *(proxy)* | `0.4727` | **`0.6455`** |
| **Source Hit Recall@5** *(proxy)* | `0.8636` (`19/22`) | **`0.9545`** (`21/22`) |
| **Source MRR@5** *(proxy)* | `0.7083` | **`0.8879`** |
| **In-scope Mean Top-1 Similarity** | `0.7654` | **`0.7878`** |
| **Out-of-Scope Mean Top-1 Similarity** | `0.5849` | `0.6305` |
| **Mean Query Latency (ms)** (`p95`) | `5.782` (`7.642`) | **`5.805`** (`6.575`) |
| **Unique Sources Retrieved (Top-5)** | `18 / 19` (`94.74%`) | `24 / 31` (`77.42%`) |

- **Remaining Synonym Miss (`1 / 22`):** `KB-Q16` (*"air trapping outside the lung between chest wall and pleura"*) still favors longer pleural/emphysema texts (`pleural_thickening_cxr_screening_pmc6612134.txt` at `0.7380`) over the compact `2`-chunk `collapsed_lung_nlm_topic.txt`.
- **OOS Cosine Shift Caution:** Out-of-scope pancreatic chemotherapy (`KB-Q23`) reaches `0.6718` similarity against oncology/nodule chunks, reinforcing why safe refusal depends on `GroundedAnswerGenerator` prompt + lexical gating rather than similarity cutoff alone.

---

## 4. Index Integrity & Provenance
- **Embeddings (`knowledge_base/vector_index/medical_embeddings.npy`):** `(216, 384)` `float32`, zero `NaN`/`Inf`, L2 norm `min=1.0`, `max=1.0`.
- **Chunk Metadata (`medical_chunk_metadata.json`):** `216` records matching `source_registry.csv` (`31` unique open documents, `60` disease-tag rows, `0` `/ency/` URLs).
