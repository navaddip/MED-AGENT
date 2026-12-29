# Model, Software, and Medical Content Licensing Audit (Phase 5)

**Updated Audit Date:** 2026-12-29  
**Project Code Ownership:** Original MedAgent source code authored by Navaddip Chowdary and MedAgent contributors (`https://github.com/navaddip/MED-AGENT`), released under the **MIT License** (see root [`LICENSE`](../LICENSE)).

---

## 1. Original Project Files vs. Third-Party Components

| Component | Path / Identifier | Author / Holder | License / Terms | Permitted Usage & Uncertainty Notes |
|---|---|---|---|---|
| **Original Source Code & Docs** | `app/`, `evaluation/`, `frontend/src/`, `scripts/`, `src/`, `tests/`, `notebooks/`, `config.py`, `docs/`, `README.md`, `no_finding_educational_note.txt` | Navaddip Chowdary & MedAgent Contributors | **MIT License** | Academic, educational, research, modification, redistribution of **code/docs only**; keep non-diagnostic warning |
| **Trained Classifier Checkpoints** | `models/checkpoints/best_model.pth`, `models/final_densenet121.pth` | Trained locally on NIH ChestX-ray14 from TorchVision DenseNet121 | Derived research artifact (**NOT** covered by MIT grant) | Excluded from Git; downstream research sharing must credit NIH ChestX-ray14 and prohibit clinical use |
| **NIH ChestX-ray14** | `data/raw/images/`, `data/processed/*` | NIH Clinical Center (`Wang et al., 2017`) | NIH Clinical Center unrestricted research/educational terms | Requires credit to NIH Clinical Center & CVPR 2017 citation; excludes clinical deployment warranty |
| **TorchVision / PyTorch / CUDA Runtime** | `torch==2.13.0+cu130`, `torchvision==0.28.0+cu130` | PyTorch Contributors / NVIDIA | **BSD-3-Clause** (PyTorch/TorchVision); NVIDIA CUDA runtime EULA for GPU wheels | Retain BSD notices; adhere to NVIDIA redistributable terms if bundling GPU wheels |
| **`BAAI/bge-small-en-v1.5`** | Retrieval embedder | Beijing Academy of Artificial Intelligence | **MIT License** | Retain MIT attribution |
| **FastEmbed & ONNX Runtime** | `fastembed==0.9.0`, `onnxruntime==1.31.0` | Qdrant / Microsoft | **Apache-2.0** / **MIT** | Retain upstream license/NOTICE files |
| **Ollama & Llama 3.2 (`llama3.2:3b`)** | Local LLM runtime & weights | Ollama (`MIT`); Meta Platforms, Inc. (**Llama 3.2 Community License**) | **Meta Llama 3.2 Community License Agreement** | Weights pulled separately (`ollama pull llama3.2:3b`). Must display *"Built with Llama"*, carry Meta copyright notice, enforce Meta AUP, and respect the 700M MAU threshold |
| **External Validation Benchmarks (Pending)** | CheXpert, MIMIC-CXR-JPG, VinDr-CXR, PadChest | Stanford / PhysioNet / BIMCV | Dataset-specific DUAs & CITI rules | Never downloaded or redistributed without human DUA sign-off (`PENDING_AUTHORIZED_DATASET`) |

---

## 2. Medical Knowledge-Base Source Governance (`knowledge_base/source_registry.csv`)

All 33 documents (`62` registry mappings) are tracked with explicit URL, publisher, access date, coverage role, and license status:

| Source Group | Count | Upstream Holder | License / Permission Status | Redistribution Readiness |
|---|---|---|---|---|
| **NLM MedlinePlus Health Topics (XML API)** | `20` files (`NLM-HT-01`..`20`) | U.S. National Library of Medicine (`NIH`) | **U.S. Gov Public Domain (`17 U.S.C. § 105`)** with attribution | Safe to redistribute openly; credit *MedlinePlus, National Library of Medicine*; never imply endorsement |
| **NHLBI Health Topics** | `2` files (`NHLBI-PD-01`..`02`) | U.S. National Heart, Lung, and Blood Institute (`NIH`) | **U.S. Gov Public Domain (`17 U.S.C. § 105`)** | Safe to redistribute openly; credit NHLBI / NIH |
| **NCI PDQ Lung Cancer Screening** | `1` file (`NCI-PDQ-01`) | U.S. National Cancer Institute (`NIH`) | **Free of copyright (NCI text reuse policy)** | Text safe to redistribute openly with NCI attribution (`cancer.gov/policies/copyright-reuse`); third-party graphics excluded |
| **PMC Open Access Excerpts** | `7` files (`PMC-CCBY-01`..`07`) | Respective Authors / Journals via PMC XML | **Pure `CC BY 2.0` / `CC BY 4.0`** (verified `<permissions/license>`, zero NC/ND) | Safe to redistribute openly **with mandatory author, title, journal, year, license URL, and plain-text excerpt notice** (`THIRD_PARTY_NOTICES.md`) |
| **Project Educational Note** | `1` file (`PROJ-EDU-01`) | MedAgent Contributors | **MIT License** | Explains `No Finding` non-disease semantics |
| **Legacy A.D.A.M. Medical Encyclopedia Excerpts** | `2` files (`LEGACY-ENCY-01`..`02`) + derived baseline chunks | **A.D.A.M., Inc. / Ebix** | **RESTRICTED (`restricted_third_party_adam_do_not_redistribute`)** | **Cannot be redistributed without written A.D.A.M. permission.** Kept locally only; excluded cleanly via `scripts/rebuild_knowledge_index.py --exclude-restricted` prior to public releases |

---

## 3. Identified Uncertainties & Owner Review Items
1. **Git History Cleanup Decision:** Because legacy A.D.A.M. `/ency/` files and baseline chunks were previously committed to the upstream Git history, repository maintainers should review whether to untrack + rebuild with `--exclude-restricted` and purge legacy blobs from Git history before publishing formal public release bundles.
2. **External Clinical / Commercial Use:** Neither upstream dataset/model terms (`NIH ChestX-ray14`, `Meta Llama 3.2`, `NLM`, `PMC CC BY`) nor MedAgent's MIT license grant regulatory or medical liability clearance; deployment remains strictly educational/research.
