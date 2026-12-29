# MedAgent Medical Knowledge-Base Coverage and Expansion Report

**Status:** Expanded curated corpus active (`v3`: **33** documents, **227** chunks, `BAAI/bge-small-en-v1.5`, L2-normalized `384`-d vectors)  
**Baseline Preserved:** Both `v1` (`11` chunks / `2` legacy files in `knowledge_base/backups/vector_index_baseline/`) and `v2` (`74` chunks / `19` files in `knowledge_base/backups/vector_index_v2_74chunks/`) are preserved immutably alongside `knowledge_base/backups/vector_index_v3_expanded/`.  
**Human Evaluation Boundary:** Automated source-tag retrieval metrics (`source_precision_at_5`, `source_hit_recall_at_5`, `source_mrr_at_5`) check ONLY whether retrieved filenames match curated target documents. Genuine human relevance and claim-grounding labels remain **pending human review** (`0` human labels confirmed; see `docs/HUMAN_RAG_EVALUATION_RESULTS.md`).

---

## 1. Phase 2 Expansion Summary and Target Classes

The `v2` knowledge base (`19` documents, `74` chunks) relied on 16 general NLM MedlinePlus Health Topics, 1 non-disease `No Finding` educational note, and 2 legacy restricted A.D.A.M. Medical Encyclopedia `/ency/` files, leaving 7 target classes with only partial related topics or a retrieval miss (`Consolidation`).

Using official public-domain APIs/web sources (`NLM MedlinePlus XML`, `NIH/NHLBI`, `NIH/NCI PDQ`) and peer-reviewed `PubMed Central` Open Access XML articles verified programmatically to carry pure **`CC BY 2.0` or `CC BY 4.0`** licenses (zero `CC BY-NC` and zero `CC BY-ND` articles), **14 new educational/clinical documents** were ingested without removing existing files or scraping restricted `/ency/` pages.

| Class Investigated | `v2` Baseline Status | `v3` Expanded Coverage | Newly Added Verified Sources | Honest Remaining Limitation |
|---|---|---|---|---|
| **Cardiomegaly** | Related topics only; `sim=0.7348` | `direct_partial_depth` (`1` direct, `3` related, `26` chunks; top-1 `sim=0.7632`) | `cardiomegaly_ctr_radiography_pmc5579422.txt` (`CC BY 2.0`) | No standalone NLM MedlinePlus patient monograph titled *Cardiomegaly*; `PMC5579422` focuses specifically on PA CXR CTR/TCD measurement thresholds |
| **Consolidation** | **Miss** on `KB-Q03`; related only | `direct_partial_depth` (`1` direct, `7` related, `60` chunks; `KB-Q03` proxy miss at rank 1–5) | `consolidation_copd_pmc6024675.txt` (`CC BY 4.0`), `pneumonia_diagnosis_nhlbi_public_domain.txt`, `ards_nhlbi_public_domain.txt`, `tuberculosis_nlm_topic.txt`, `pulmonary_edema_imaging_pmc13051549.txt` | Lacks a general non-COPD open-license monograph solely dedicated to lobar/alveolar consolidation (StatPearls/Radiopaedia equivalents carry `-ND`/`-NC-SA` limits); in `KB-Q03`, alveolar fluid/edema pictorial text (`0.7674`) outranked `consolidation_copd_pmc6024675.txt` |
| **Edema** | General peripheral swelling + HF only | `direct_coverage` (`2` direct, `3` related, `38` chunks; top-1 `sim=0.8027`) | `pulmonary_edema_imaging_pmc13051549.txt` (`CC BY 4.0`), `ards_nhlbi_public_domain.txt`, `respiratory_failure_nlm_topic.txt` | General `edema_nlm_topic.txt` remains peripheral-edema focused; pulmonary-specific coverage relies on `PMC13051549` (radiology pictorial essay) and NHLBI ARDS |
| **Infiltration** | Related topics only | `related_coverage_only` (`0` direct, `9` related, `53` chunks; top-1 `sim=0.7390`) | `tuberculosis_nlm_topic.txt`, `sarcoidosis_nlm_topic.txt`, `respiratory_failure_nlm_topic.txt`, `pneumonia_diagnosis_nhlbi_public_domain.txt`, `ards_nhlbi_public_domain.txt` | `"Infiltration"` is a heterogeneous umbrella radiographic term rather than a single standalone patient disease entity; no standalone open-license monograph ingested |
| **Mass** | Oncology/lung taxonomy only | `direct_partial_depth` (`1` direct, `5` related, `53` chunks; top-1 `sim=0.7463`) | `cxr_lung_cancer_nodule_mass_pmc13045688.txt` (`CC BY 4.0`), `solitary_pulmonary_nodule_pmc4938621.txt` (`CC BY 4.0`), `lung_cancer_screening_pdq_nci.txt`, `sarcoidosis_nlm_topic.txt` | Benign/non-neoplastic lung mass differential is split across lung cancer screening, nodule (>30 mm threshold), and granuloma sources rather than a standalone *Lung Mass* monograph |
| **Nodule** | Oncology/lung taxonomy only (`sim=0.7015`) | `direct_coverage` (`2` direct, `5` related, `60` chunks; top-1 `sim=0.7784`) | `solitary_pulmonary_nodule_pmc4938621.txt` (`CC BY 4.0`), `cxr_lung_cancer_nodule_mass_pmc13045688.txt` (`CC BY 4.0`), `lung_cancer_screening_pdq_nci.txt`, `sarcoidosis_nlm_topic.txt`, `tuberculosis_nlm_topic.txt` | Fleischner Society CT-surveillance tables themselves are separately copyrighted; open clinical/screening summaries cover general CXR/CT nodule evaluation instead |
| **Pleural_Thickening** | Pleural/mesothelioma topics only | `direct_coverage` (`2` direct, `3` related, `49` chunks; top-1 `sim=0.8198`) | `diffuse_pleural_thickening_pmc2553409.txt` (`CC BY 2.0`), `pleural_thickening_cxr_screening_pmc6612134.txt` (`CC BY 4.0`), `asbestos_nlm_topic.txt` | Clinical literature emphasizes asbestos-related diffuse thickening and routine apical caps; infectious/post-empyema fibrothorax is summarized within differential diagnosis sections |

---

## 2. Full 15-Class Coverage Breakdown (`outputs/final_evaluation/knowledge_coverage_report.csv`)

- **Direct Multi-Source Coverage (`7` disease classes):** `Edema`, `Emphysema`, `Fibrosis`, `Nodule`, `Pleural_Thickening`, `Pneumonia`, `Pneumothorax`.
- **Direct Single-Source + Related/Legacy (`6` disease classes):** `Atelectasis`, `Cardiomegaly`, `Consolidation`, `Effusion`, `Hernia`, `Mass`.
- **Related Coverage Only (`1` disease class):** `Infiltration` (`0` direct standalone sources; `9` related pulmonary etiology/imaging documents).
- **Non-Disease Educational Explanation (`1` label, strictly separated):** `No Finding` (`no_finding_educational_note.txt` + `xrays_and_imaging_nlm_topic.txt`; explains retrospective NIH report-extraction semantics and warns that a negative classifier output never rules out clinical disease).

| Class | Tier | Approved Sources (Direct / Related) | Legacy Restricted | Approved Chunks | Top-1 Source & Similarity (`v3`) | Status |
|---|---|---|---|---|---|---|
| `Atelectasis` | `direct_partial_depth` | 1 (1 / 0) | 1 | 2 | `atelectasis_medlineplus.txt` (`0.8903`) | `pass_direct_hit` |
| `Cardiomegaly` | `direct_partial_depth` | 4 (1 / 3) | 0 | 26 | `cardiomegaly_ctr_radiography_pmc5579422.txt` (`0.7632`) | `pass_direct_or_related_hit` |
| `Consolidation` | `direct_partial_depth` | 8 (1 / 7) | 0 | 60 | `pulmonary_edema_imaging_pmc13051549.txt` (`0.7674`) | `miss` (expected pneumonia/COPD list outranked by edema consolidation chunk) |
| `Edema` | `direct_coverage` | 5 (2 / 3) | 0 | 38 | `pulmonary_edema_imaging_pmc13051549.txt` (`0.8027`) | `pass_direct_hit` |
| `Effusion` | `direct_partial_depth` | 2 (1 / 1) | 1 | 10 | `pleural_effusion_medlineplus.txt` (`0.8549`) | `pass_direct_or_related_hit` |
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

## 3. Retrieval Regression Comparison (`v1` vs `v2` vs `v3`)

Measured via `scripts/evaluate_kb_retrieval.py` across 26 regression queries (`22` queries with expected curated source filenames + `2` ambiguous + `2` out-of-scope; see `outputs/final_evaluation/kb_retrieval_comparison.json`):

| Metric | `v1` Baseline (`11` chunks, `2` docs) | `v2` Expanded (`74` chunks, `19` docs) | `v3` Expanded (`227` chunks, `33` docs) |
|---|---|---|---|
| **Source Precision@5** *(proxy)* | `0.0727` | `0.5364` | **`0.6818`** |
| **Source Hit Recall@5** *(proxy)* | `0.0909` | `0.8636` | **`0.9091`** (`20/22`) |
| **Source MRR@5** *(proxy)* | `0.0909` | `0.7614` | **`0.8561`** |
| **In-scope Mean Top-1 Similarity** | `0.7108` | `0.7654` | **`0.7938`** |
| **Out-of-Scope Mean Top-1 Similarity** | `0.5688` | `0.5849` | `0.6305` |
| **Mean Latency (ms)** | `99.752` | `90.917` | `101.076` |
| **Unique Sources Retrieved (Top-5)** | `2 / 2` (`100%`) | `18 / 19` (`94.74%`) | `25 / 33` (`75.76%`) |

### Representative Retrieval Examples & Observed Failure Modes

- **Strong Direct Hits (`v3`):**
  - `KB-Q19_SYN_CARD` (*"cardiothoracic ratio above 50 percent enlarged heart silhouette PA radiograph"*) -> Ranks 1–3: `cardiomegaly_ctr_radiography_pmc5579422.txt` (`sim=0.7875`).
  - `KB-Q20_SYN_EDEMA` (*"hydrostatic pressure imbalance Kerley B lines bat-wing alveolar fluid overload"*) -> Ranks 1–3: `pulmonary_edema_imaging_pmc13051549.txt` (`sim=0.7827`).
  - `KB-Q13` (*"What causes diffuse pleural thickening or pleural plaques on chest X-rays?"*) -> Rank 1: `diffuse_pleural_thickening_pmc2553409.txt` (`sim=0.8198`), Rank 2: `pleural_thickening_cxr_screening_pmc6612134.txt`.
  - `KB-Q21` (multi-source heart failure / pulmonary edema / pleural effusion) -> Top-3 combines `pleural_effusion_medlineplus.txt` (`0.7877`), `heart_failure_nlm_topic.txt`, and `pulmonary_edema_imaging_pmc13051549.txt`.
- **Remaining Retrieval Misses (`2 / 22`):**
  1. `KB-Q03` (`Consolidation`: *"What causes pulmonary consolidation and air sacs filling with fluid on chest X-ray?"*): Top-3 chunks came from `pulmonary_edema_imaging_pmc13051549.txt` (`0.7674`), which explicitly describes alveolar fluid accumulation and central consolidations, while `consolidation_copd_pmc6024675.txt` and `pneumonia_diagnosis_nhlbi_public_domain.txt` were outranked.
  2. `KB-Q16` (`Pneumothorax` synonym: *"air trapping outside the lung between chest wall and pleura"*): Ranked `pleural_thickening_cxr_screening_pmc6612134.txt` (`0.7380`), `diffuse_pleural_thickening_pmc2553409.txt`, and `emphysema_nlm_topic.txt` above the brief `2`-chunk `collapsed_lung_nlm_topic.txt` patient topic (`"air trapping"` / `"chest wall"` lexical overlap favored longer thoracic papers).
- **Out-of-Scope Similarity Shift Caution:** Adding longer oncology/nodule papers increased the out-of-scope pancreatic chemotherapy query (`KB-Q23`) top-1 cosine similarity from `0.5997` (`v2`) to `0.6718` (`v3`, matching `solitary_pulmonary_nodule_pmc4938621.txt`), confirming that safe out-of-scope refusal must continue to rely on prompt/topic gating in `answer_generator.py` rather than raw cosine threshold alone.

---

## 4. Source Licensing, Provenance, and Vector Index Integrity

- **Registry:** `knowledge_base/source_registry.csv` (`62` rows linking `33` unique local documents via `source_id`, `coverage_role`, `source_url`, `publisher`, `permission_status`, `attribution_requirements`, and `verified_by`).
- **License Classes Present:**
  1. `public_domain_us_gov_nlm_with_attribution` (`20` NLM MedlinePlus Health Topics XML, `17 U.S.C. 105`)
  2. `public_domain_us_gov_nih_nhlbi` & `public_domain_us_gov_nih_nci` (`3` NHLBI / NCI PDQ resources)
  3. `cc_by_2_0_open_access_with_attribution` & `cc_by_4_0_open_access_with_attribution` (`7` PubMed Central XML excerpts verified programmatically against `<permissions/license>`, excluding `-NC` and `-ND` licenses; tables and reference lists omitted per adaptation notices)
  4. `mit_project_note_public_domain_ref` (`1` `No Finding` educational note)
  5. `restricted_third_party_adam_do_not_redistribute` (`2` legacy A.D.A.M. `/ency/` files preserved locally for baseline reproducibility; must NOT be redistributed publicly)
- **Integrity Checks (`validate_index_integrity`):**
  - `medical_embeddings.npy`: shape `(227, 384)`, `float32`, zero `NaN`/`Inf`, L2 norm `min=1.0`, `max=1.0`.
  - `medical_chunk_metadata.json`: length `227` matching vector row count; `100%` of chunks retain non-empty `chunk_id`, `document_id`, `source_name`, `source_title`, and HTTP/HTTPS `source_url`.
  - Reproducibility scripts: `scripts/fetch_nlm_health_topics.py`, `scripts/fetch_kb_expansion_sources.py`, `scripts/rebuild_knowledge_index.py`, and `scripts/evaluate_kb_retrieval.py`.
