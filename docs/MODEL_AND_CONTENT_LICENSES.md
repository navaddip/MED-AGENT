# Model, Software, and Medical Content Licensing Audit (Phase 5)

**Audit Date:** 2026-12-14  
**Project Code Ownership:** Original MedAgent source code authored by Navaddip Chowdary and MedAgent contributors (`https://github.com/navaddip/MED-AGENT`), released under the **MIT License** (see root [`LICENSE`](../LICENSE)).

---

## 1. Software & Model Component Matrix

| Component | Source / Author | License / Terms | Permitted Usage | Redistribution & Attribution Rules |
|---|---|---|---|---|
| **MedAgent Source Code** (`app/`, `frontend/`, `scripts/`, `evaluation/`, `notebooks/`, `tests/`) | Navaddip Chowdary & Contributors | **MIT License** | Academic, educational, non-clinical research, modification | Retain copyright & MIT notice; keep clinical-research disclaimer prominent |
| **DenseNet121 Architecture & ImageNet Backbone** | PyTorch / TorchVision | **BSD 3-Clause** | Open-source research & integration | Retain BSD 3-Clause copyright notice (bundled in `torchvision`) |
| **Trained MedAgent Weights (`best_model.pth`)** | Trained locally on NIH ChestX-ray14 | Derived research artifact (not MIT software) | Research & educational evaluation only | Not committed to Git; downstream users sharing checkpoints must include NIH ChestX-ray14 acknowledgment & non-clinical research restriction |
| **NIH ChestX-ray14** | NIH Clinical Center (`Wang et al., 2017`) | NIH Clinical Center unrestricted research/educational terms | Research & educational benchmarking | Mandatory acknowledgment of NIH Clinical Center, URL link, and CVPR 2017 paper citation; never clinical validation |
| **`BAAI/bge-small-en-v1.5`** | BAAI (HuggingFace) | **MIT License** | Embedding retrieval & similarity search | Retain MIT license attribution in notices |
| **FastEmbed & ONNX Runtime** | Qdrant / Microsoft | **Apache-2.0** / **MIT** | Local CPU ONNX inference | Retain Apache-2.0 / MIT notices |
| **Llama 3.2 (`llama3.2:3b`)** | Meta Platforms, Inc. via Ollama | **Llama 3.2 Community License Agreement** | Commercial/research allowed under `<=700M` MAU cap | Include *"Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved."*, display *"Built with Llama"*, enforce Meta AUP |

---

## 2. Medical Knowledge-Base Source Governance

Every file ingested into `knowledge_base/raw_docs/` is cataloged in [`knowledge_base/source_registry.csv`](../knowledge_base/source_registry.csv).

| Source Group | Files / Count | Upstream Holder | Permission Status | Action Taken |
|---|---|---|---|---|
| **NLM MedlinePlus Health Topics (XML API)** | `16` `*_nlm_topic.txt` files fetched via `wsearch.nlm.nih.gov/ws/query?db=healthTopics` | U.S. National Library of Medicine (NIH) | **Public Domain** (17 U.S.C. § 105) with attribution | Safe for educational ingestion, local chunking, and attribution; must credit *MedlinePlus, National Library of Medicine* without implying endorsement |
| **MedAgent `No Finding` Educational Note** | `no_finding_educational_note.txt` (`1` file) | Project-authored (referencing public-domain NLM X-Rays & NIH ChestX-ray14 specs) | **MIT License** | Explains `No Finding` label semantics and negative-result limits |
| **Pre-Existing Starter MedlinePlus Medical Encyclopedia** | `atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt` (`2` legacy files) | **A.D.A.M., Inc. / Ebix** (copyrighted third-party material on `medlineplus.gov/ency/`) | **Restricted (`restricted_third_party_adam_do_not_redistribute`)** | Pre-existing baseline artifacts preserved locally so NB06–NB10 provenance remains intact; **zero additional `/ency/` pages scraped**; public redistributors must exclude these two files or obtain written consent from A.D.A.M., Inc. |

---

## 3. Compliance Summary & Release Guardrails
1. **No Unlicensed Scraping:** Phase 2 expanded ONLY from official NLM Web Service Health Topics XML (never `/ency/`, UpToDate, Elsevier, or commercial encyclopedias).
2. **Traceability:** Every chunk in `knowledge_base/vector_index/medical_chunk_metadata.json` carries `source_url`, `source_title`, `permission_status`, and `chunk_sha256`.
3. **Clear Boundary on Clinical Use:** Neither the MIT code license, NLM Health Topics, NIH ChestX-ray14, nor Meta Llama 3.2 authorizes medical device deployment.
