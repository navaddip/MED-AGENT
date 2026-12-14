# Third-Party Notices & Attributions

MedAgent integrates open-source libraries, pretrained models, research datasets, and public health educational resources. Users and downstream distributors must honor all applicable upstream terms below.

---

## 1. Research Dataset Attribution

### NIH ChestX-ray14
- **Provider:** National Institutes of Health (NIH) Clinical Center
- **Official Source:** `https://nihcc.app.box.com/v/ChestXray-NIHCC`
- **Terms:** Unrestricted research and educational access with required attribution and academic citation; dataset images (`data/raw/images/`) are excluded from this repository.
- **Required Citation:**
  > Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri, Ronald M. Summers. *"ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases."* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017.

---

## 2. Pretrained Models & Weights

### Meta Llama 3.2 (`llama3.2:3b` via Ollama)
- **License:** Meta Llama 3.2 Community License Agreement (`https://www.llama.com/llama3_2/license/`)
- **Required Notice:**  
  > *Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.*
- **Key Obligations:** Built with Llama; comply with Meta's Acceptable Use Policy; do not distribute to organizations exceeding 700 million monthly active users without a separate Meta license; note EU-domiciled multimodal clauses where applicable. Model weights are downloaded locally via `ollama pull llama3.2:3b` and are not bundled in Git.

### BAAI/bge-small-en-v1.5 (FastEmbed Retrieval Embeddings)
- **Author:** Beijing Academy of Artificial Intelligence (BAAI)
- **License:** MIT License
- **Engine:** Qdrant FastEmbed (`Apache-2.0`) over ONNX Runtime (`MIT`)

### Torchvision DenseNet121 Pretrained Backbone
- **Provider:** PyTorch / TorchVision Contributors
- **License:** BSD 3-Clause License (`torchvision==0.28.0+cu130`)

---

## 3. Medical Knowledge-Base Sources

### NLM MedlinePlus Health Topics (XML Web Service)
- **Sources:** `knowledge_base/raw_docs/*_nlm_topic.txt` (`16` documents)
- **Canonical Endpoint:** `https://wsearch.nlm.nih.gov/ws/query?db=healthTopics`
- **Status:** U.S. Federal Government Public Domain (17 U.S.C. § 105)
- **Attribution Requirement:** *"Source: MedlinePlus, National Library of Medicine."* Do not use NLM/NIH logos or imply government endorsement of MedAgent or derivative applications.

### Pre-Existing Legacy MedlinePlus Medical Encyclopedia Excerpts (Restricted)
- **Files:** `knowledge_base/raw_docs/atelectasis_medlineplus.txt`, `knowledge_base/raw_docs/pleural_effusion_medlineplus.txt`
- **Upstream Copyright Holder:** A.D.A.M., Inc. / Ebix (licensed to NLM for display on `medlineplus.gov/ency/`)
- **Restriction:** Copyrighted third-party medical encyclopedia text. Prohibits scraping, redistribution, modification, or commercial/AI reuse without written consent from A.D.A.M., Inc. Retained locally solely for historical reproducibility with Phase 2 registry flag `restricted_third_party_adam_do_not_redistribute`. Remove or omit before publishing public binary/corpus bundles, relying on the 16 public-domain NLM Health Topics instead.

---

## 4. Open-Source Software Dependencies (Verified Installed Versions)

| Component | Version | License |
|---|---|---|
| FastAPI | `0.165.0` | MIT |
| Pydantic | `2.14.4` | MIT |
| Uvicorn | `0.55.0` | BSD-3-Clause |
| PyTorch (`torch`) | `2.13.0+cu130` | BSD-3-Clause / Apache-2.0 / MIT components |
| TorchVision (`torchvision`) | `0.28.0+cu130` | BSD |
| FastEmbed | `0.9.0` | Apache-2.0 |
| ONNX Runtime | `1.31.0` | MIT |
| NumPy | `2.5.4` | BSD-3-Clause |
| SciPy | `1.18.0` | BSD-3-Clause |
| Pandas | `3.0.6` | BSD-3-Clause |
| scikit-learn | `1.9.0` | BSD-3-Clause |
| Pillow | `12.3.0` | MIT-CMU |
| Matplotlib | `3.11.2` | PSF / Matplotlib License |
| Requests | `2.34.2` | Apache-2.0 |
| Pytest | `9.2.0` | MIT |
| React / React-DOM | `^18.3.1` | MIT |
| Vite / Vitest | `^6.2.0` / `^3.0.9` | MIT |
