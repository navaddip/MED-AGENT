# Model, Software, and Medical Content Licensing Audit

**Updated Audit Date:** 2026-12-29  
**Project Code Ownership:** Original MedAgent source code authored by Navaddip Chowdary and MedAgent contributors (`https://github.com/navaddip/MED-AGENT`), released under the **MIT License** (see root [`LICENSE`](../LICENSE)).

---

## 1. Original Project Files vs. Third-Party Components

| Component | Path / Identifier | Author / Holder | License / Terms | Permitted Usage & Governance Notes |
|---|---|---|---|---|
| **Original Source Code & Docs** | `app/`, `evaluation/`, `training/`, `frontend/src/`, `scripts/`, `tests/`, `notebooks/`, `docs/`, `README.md`, `no_finding_educational_note.txt` | Navaddip Chowdary & MedAgent Contributors | **MIT License** | Research, educational, modification, and redistribution of **code/docs only**; preserve medical disclaimer |
| **Trained Classifier Checkpoints** | `models/checkpoints/best_model.pth`, `models/final_densenet121.pth` | Trained locally on NIH ChestX-ray14 from TorchVision DenseNet121 | Derived NIH ChestX-ray14 artifact (**excluded from Git**) | See [`MODEL_WEIGHTS_DISTRIBUTION.md`](MODEL_WEIGHTS_DISTRIBUTION.md) for research-only attribution & weight-sharing policy |
| **NIH ChestX-ray14** | `data/raw/images/`, `data/processed/*` | NIH Clinical Center (`Wang et al., 2017`) | NIH Clinical Center research/educational terms | Requires credit to NIH Clinical Center & CVPR 2017 paper; non-clinical use only |
| **TorchVision / PyTorch / CUDA Runtime** | `torch`, `torchvision` | PyTorch Contributors / NVIDIA | **BSD-3-Clause** (PyTorch/TorchVision); NVIDIA CUDA runtime EULA | Users install PyTorch CPU or CUDA wheels directly; not bundled in Git |
| **`BAAI/bge-small-en-v1.5`** | Retrieval embedder | Beijing Academy of Artificial Intelligence | **MIT License** | Retain MIT attribution |
| **FastEmbed & ONNX Runtime** | `fastembed`, `onnxruntime` | Qdrant / Microsoft | **Apache-2.0** / **MIT** | Retain upstream license/NOTICE files |
| **Ollama & Llama 3.2 (`llama3.2:3b`)** | Local LLM runtime & weights | Ollama (`MIT`); Meta Platforms, Inc. | **Meta Llama 3.2 Community License Agreement** | Pulled locally (`ollama pull llama3.2:3b`); retain *"Built with Llama"* & Meta AUP compliance |
| **External Validation Benchmarks (Pending)** | CheXpert, MIMIC-CXR-JPG, VinDr-CXR, PadChest | Stanford / PhysioNet / VinBigData / BIMCV | Dataset-specific DUAs & CITI rules | Requires authorized access + signed DUA (`PENDING_AUTHORIZED_DATASET`) |

---

## 2. Active Medical Knowledge-Base Source Governance (`knowledge_base/source_registry.csv` — `31` Documents, `60` Tag Rows)

| Source Group | Count | Upstream Holder | License / Permission Status | Redistribution Readiness |
|---|---:|---|---|---|
| **NLM MedlinePlus Health Topics (XML API)** | `20` files (`NLM-HT-01`..`20`) | U.S. National Library of Medicine (`NIH`) | **U.S. Gov Public Domain (`17 U.S.C. § 105`)** with attribution | Openly redistributable; credit *MedlinePlus, National Library of Medicine*; never imply endorsement |
| **NHLBI Health Topics** | `2` files (`NHLBI-PD-01`..`02`) | U.S. National Heart, Lung, and Blood Institute (`NIH`) | **U.S. Gov Public Domain (`17 U.S.C. § 105`)** | Openly redistributable with NHLBI / NIH attribution |
| **NCI PDQ Lung Cancer Screening** | `1` file (`NCI-PDQ-01`) | U.S. National Cancer Institute (`NIH`) | **Free of copyright (NCI text reuse policy)** | Text openly redistributable with NCI attribution (`cancer.gov/policies/copyright-reuse`); graphics excluded |
| **PMC Open Access Excerpts** | `7` files (`PMC-CCBY-01`..`07`) | Respective Authors / Journals via PMC XML | **Pure `CC BY 2.0` / `CC BY 4.0`** (verified `<permissions/license>`, zero NC/ND) | Openly redistributable with author, title, journal, year, license URL, and adaptation notice (`THIRD_PARTY_NOTICES.md`) |
| **Project Educational Note** | `1` file (`PROJ-EDU-01`) | MedAgent Contributors | **MIT License** | Explains `No Finding` non-disease label semantics |
| **Restricted Legacy `/ency/` Files** | **`0` in active repository** | Previously A.D.A.M., Inc. / Ebix | **Removed in Phase 6** | Deleted from working tree, `source_registry.csv`, and `vector_index/` (`docs/CONTENT_GOVERNANCE_AUDIT.md`) |

---

## 3. Owner Action / Compliance Notes
1. **Git History Cleanup Decision:** Historical Git commits prior to the Phase 6 cleanup (`cd42ea8`..`5bc9b55`) still contain the deleted A.D.A.M. `/ency/` files in Git object history until history rewriting (`git filter-repo`) + force-push is explicitly executed by the repository owner.
2. **Non-Clinical Boundary:** Upstream open-content and open-source licenses do not confer FDA/CE medical clearance.
