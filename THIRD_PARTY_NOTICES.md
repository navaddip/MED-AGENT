# Third-Party Notices & Attributions

MedAgent integrates original MIT-licensed source code alongside open-source libraries, pretrained model weights, research datasets, U.S. federal public-domain health resources, and Creative Commons Attribution (`CC BY`) scientific literature excerpts. Users and downstream distributors must honor all applicable upstream terms below.

---

## 1. Research Dataset Attribution

### NIH ChestX-ray14
- **Provider:** National Institutes of Health (NIH) Clinical Center
- **Official Source:** `https://nihcc.app.box.com/v/ChestXray-NIHCC`
- **Terms:** Unrestricted research and educational access with required acknowledgment and academic citation; raw radiographs (`data/raw/images/`) and processed splits (`data/processed/*.csv`) are excluded from Git tracking. Note: Terms allow academic/educational research use; clinical deployment is not authorized.
- **Required Citation:**
  > Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri, Ronald M. Summers. *"ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases."* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2017.

---

## 2. Pretrained Models, Inference Runtime & Weights

### Meta Llama 3.2 (`llama3.2:3b` via Ollama)
- **Model License:** Meta Llama 3.2 Community License Agreement (`https://www.llama.com/llama3_2/license/`)
- **Runtime Host:** Ollama (`MIT License`, `https://github.com/ollama/ollama`) — model weights are pulled locally via `ollama pull llama3.2:3b` and are never bundled in Git.
- **Required Notice:**  
  > *Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.*
- **Key Obligations:** Include "Built with Llama" where required; obey Meta's Acceptable Use Policy; do not distribute to organizations exceeding 700 million monthly active users without a separate Meta license; note EU-domiciled multimodal restrictions where applicable.

### `BAAI/bge-small-en-v1.5` (FastEmbed Retrieval Embeddings)
- **Author:** Beijing Academy of Artificial Intelligence (BAAI)
- **License:** MIT License
- **Engine:** Qdrant FastEmbed (`Apache-2.0`) over ONNX Runtime (`MIT`)

### TorchVision DenseNet121 Pretrained Backbone
- **Provider:** PyTorch / TorchVision Contributors
- **License:** BSD 3-Clause License (`torchvision==0.28.0+cu130`); CUDA toolkit runtime binaries installed in local PyTorch wheel distributions are governed by the NVIDIA CUDA EULA / PyTorch distribution notices.

---

## 3. Medical Knowledge-Base Sources (`knowledge_base/source_registry.csv`)

### 3A. U.S. Federal Government Public Domain Resources (`17 U.S.C. § 105`)
- **NLM MedlinePlus Health Topics XML Service (`20` documents, `NLM-HT-01`..`NLM-HT-20`):**  
  Retrieved from `https://wsearch.nlm.nih.gov/ws/query?db=healthTopics`. Public domain under `17 U.S.C. § 105`.  
  *Required Attribution:* `"Source: MedlinePlus, National Library of Medicine."` Do not use NLM/NIH logos or imply NIH/NLM endorsement.
- **NIH NHLBI Health Topics (`2` documents, `NHLBI-PD-01`..`02`):**  
  `https://www.nhlbi.nih.gov/health/ards` and `https://www.nhlbi.nih.gov/health/pneumonia/diagnosis`. U.S. Federal Government Public Domain (`17 U.S.C. § 105`).  
  *Required Attribution:* `"Source: National Heart, Lung, and Blood Institute (NHLBI), National Institutes of Health."`
- **NIH National Cancer Institute PDQ (`1` document, `NCI-PDQ-01`):**  
  *Lung Cancer Screening (PDQ®) – Patient Version* (`https://www.cancer.gov/types/lung/patient/lung-screening-pdq`). Per `https://www.cancer.gov/policies/copyright-reuse`, NCI text is free of copyright and reusable with attribution to the National Cancer Institute (associated graphics remain excluded; text-only ingested).

### 3B. Peer-Reviewed Open Access Excerpts (`CC BY 2.0` / `CC BY 4.0` Only — No NC/ND)
Every PubMed Central article below was verified programmatically via NCBI PMC XML `<permissions/license>` to carry an unrestricted Attribution license (excluding `CC BY-NC`, `CC BY-ND`, StatPearls, and A.D.A.M. `/ency/`). Plain-text clinical/radiologic sections were adapted (tables, reference lists, and figures omitted):

| Registry ID | Citation (Authors, Year, Title, Journal, PMCID URL) | License & Adaptation Notice |
|---|---|---|
| `PMC-CCBY-01` | Brakohiapa EKK, Botwe BO, Sarkodie BD et al. (2017). *"Radiographic determination of cardiomegaly using cardiothoracic ratio and transverse cardiac diameter: can one size fit all? Part one."* *The Pan African Medical Journal*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC5579422/` | **CC BY 2.0** (`https://creativecommons.org/licenses/by/2.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-02` | Dias MM, Fonseca EKUN, Aquino LC et al. (2025). *"Pulmonary edema: what can it tell us? A pictorial essay."* *Radiologia Brasileira*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC13051549/` | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-03` | Miles SE, Sandrini A, Johnson AR et al. (2008). *"Clinical consequences of asbestos-related diffuse pleural thickening: A review."* *Journal of Occupational Medicine and Toxicology*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC2553409/` | **CC BY 2.0** (`https://creativecommons.org/licenses/by/2.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-04` | Saito A, Hakamata Y, Yamada Y et al. (2019). *"Pleural thickening on screening chest X-rays: a single institutional study."* *Respiratory Research*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC6612134/` | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-05` | Hurst JR (2018). *"Consolidation and Exacerbation of COPD."* *Medical Sciences*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC6024675/` | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-06` | Lumbreras B, Vilar J, González-Álvarez I et al. (2016). *"The Fate of Patients with Solitary Pulmonary Nodules: Clinical Management and Radiation Exposure Associated."* *PLoS ONE*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC4938621/` | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`); plain-text excerpt without tables/references |
| `PMC-CCBY-07` | Tugwell-Allsup JR, England A, Owen BW (2025). *"Educational insights of artificial intelligence assisted chest radiograph interpretation in lung cancer detection—pictorial review."* *BJR Artificial Intelligence*, `https://pmc.ncbi.nlm.nih.gov/articles/PMC13045688/` | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`); plain-text excerpt without tables/references |

### 3C. Project Educational Note (`PROJ-EDU-01`)
- `knowledge_base/raw_docs/no_finding_educational_note.txt`: Authored for MedAgent under **MIT License**, referencing NLM MedlinePlus X-Rays (`17 U.S.C. § 105`) and NIH ChestX-ray14 documentation.

### 3D. Pre-Existing Legacy MedlinePlus Medical Encyclopedia Excerpts (**Restricted — Do Not Redistribute**)
- **Raw Files (`LEGACY-ENCY-01..02`):** `knowledge_base/raw_docs/atelectasis_medlineplus.txt` (`https://medlineplus.gov/ency/article/000065.htm`), `knowledge_base/raw_docs/pleural_effusion_medlineplus.txt` (`https://medlineplus.gov/ency/article/000086.htm`).
- **Derived Files Containing Legacy Text:** `knowledge_base/backups/vector_index_baseline/`, `knowledge_base/processed/`, and active `knowledge_base/vector_index/` (when built without `--exclude-restricted`).
- **Upstream Copyright Holder:** **A.D.A.M., Inc. / Ebix** (licensed to NLM for display on `medlineplus.gov/ency/` only; NOT in the public domain).
- **Mandatory Compliance Action:** Prohibits scraping, redistribution, modification, or commercial/AI reuse without written consent from A.D.A.M., Inc. Downstream distributors or public releases **must** untrack these files from Git and regenerate the active index via `python scripts/rebuild_knowledge_index.py --exclude-restricted` (see [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md)).

---

## 4. Verified Open-Source Software Dependencies (`requirements.txt` & `frontend/package.json`)

| Component | Verified Version | License |
|---|---|---|
| FastAPI | `0.165.0` | MIT |
| Starlette | `1.10.0` | BSD-3-Clause |
| Pydantic / Pydantic Core | `2.14.4` / `2.50.5` | MIT |
| Uvicorn | `0.55.0` | BSD-3-Clause |
| PyTorch (`torch`) | `2.13.0+cu130` | BSD-3-Clause / Apache-2.0 / MIT components |
| TorchVision (`torchvision`) | `0.28.0+cu130` | BSD-3-Clause |
| FastEmbed | `0.9.0` | Apache-2.0 |
| ONNX Runtime | `1.31.0` | MIT |
| HuggingFace Hub | `1.33.0` | Apache-2.0 |
| OpenCV (`opencv-python`) | `5.0.0.93` | Apache-2.0 |
| NumPy | `2.5.4` | BSD-3-Clause |
| SciPy | `1.18.0` | BSD-3-Clause |
| Pandas | `3.0.6` | BSD-3-Clause |
| scikit-learn | `1.9.0` | BSD-3-Clause |
| Pillow | `12.3.0` | MIT-CMU |
| Matplotlib / Seaborn | `3.11.2` / `0.13.2` | PSF-based / BSD-3-Clause |
| Requests / HTTPX | `2.34.2` / `0.28.1` | Apache-2.0 / BSD-3-Clause |
| Pytest | `9.2.0` | MIT |
| React / React-DOM | `^18.3.1` | MIT |
| Vite / Vitest | `^6.2.0` / `^3.0.9` | MIT |
| `@testing-library/react` / `jsdom` | `^16.1.0` / `^25.0.1` | MIT |
