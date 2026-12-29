# MedAgent

**Explainable chest X-ray research and educational prototype** pairing a 15-class NIH ChestX-ray14 `DenseNet121` classifier (`Grad-CAM` / `Grad-CAM++`) with an open-licensed medical RAG pipeline (`FastEmbed` + local `Ollama`).

> [!CAUTION]
> **Research & Educational Prototype Only — Not a Medical Device.** MedAgent is not clinically validated (`PENDING_AUTHORIZED_DATASET`), does not diagnose disease or prescribe treatment, and strictly isolates raw screening predictions (`raw_uncalibrated_sigmoid`), Platt-calibrated scores, coarse visual attributions, retrieved passages, and LLM text.

![MedAgent Workspace Preview](docs/images/ui_01_overview.png)
*Dark ChatGPT-style React + Vite UI preview (`ui_01_overview.png` from an earlier 11-chunk preview prior to expanding to 216 open chunks).*

![Grad-CAM vs Grad-CAM++ Example](docs/images/gradcam_vs_gradcam_plusplus.png)
*Coarse `7x7` gradient attribution comparison on `model.features.denseblock4` ([Notebook 05](notebooks/05_gradcam_explainability.ipynb)) — visualization aid only, not segmentation.*

## Key Features
- **15-Class Radiograph Screening:** Canonical `DenseNet121` (`Grayscale -> 224x224 -> Normalize([0.5],[0.5])`) reporting raw sigmoids (`best_model.pth`, `optimal_thresholds.json`) separately from validation-fitted Platt probabilities (`calibrated_thresholds.json`).
- **Coarse Visual Attribution:** `Grad-CAM` and `Grad-CAM++` overlays with deterministic PyTorch hook cleanup (`try/finally`), blend slider, and split-wipe comparator.
- **Open-Licensed Medical RAG:** `FastEmbed` (`BAAI/bge-small-en-v1.5`) cosine retrieval over **`31` open-licensed sources (`216` normalized `384`-d chunks** across NLM MedlinePlus Health Topics, NHLBI, NCI PDQ, and CC BY PMC articles) + local `Ollama` (`llama3.2:3b`) with citation validation and offline degradation (`status="llm_offline"`).
- **Security & Guardrails:** Magic-byte/dimension/15 MB upload validation, UUID temp cleanup, basename-only logs, XML `<untrusted_evidence>` wrappers, prompt-injection stripping, and out-of-scope abstention.

## Architecture

```mermaid
flowchart LR
    U["Chest X-ray Upload"] --> API["FastAPI (app/main.py)"]
    API --> CLS["DenseNet121 Classifier"]
    CLS --> CAM["Grad-CAM / Grad-CAM++"]
    API --> EMB["FastEmbed Query Embedding"]
    EMB --> RET["NumPy Similarity Retrieval (216x384)"]
    RET --> CTX["Retrieved Medical Context"]
    CTX --> LLM["Ollama LLM (llama3.2:3b)"]
    LLM --> ANS["Cited Educational Response"]
    CLS --> FE["React Frontend"]
    CAM --> FE
    CTX --> FE
    ANS --> FE
```

Architecture & API contracts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Model metrics, Epoch 1 vs. 6 & calibration: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Evaluation Summary

| Benchmark Scope | Metric | Result | Details |
|---|---|---|---|
| **Held-Out Test Classification** (`n = 17,448`) | Macro AUROC / Micro AUROC | `0.7990` / `0.7717` | `best_model.pth` (Ep 1); Ep 6 `final_densenet121.pth`: `0.8021` / `0.8354` |
| **Test F1 Thresholds** (`optimal_thresholds.json`) | Opt Macro F1 (Default `0.50`) | `0.2853` (`0.2138`) | Validation-only F1 cutoffs; exact NB09 parity (`diff = 0.0`) |
| **Validation Calibration** (`n = 17,448` Test) | Mean ECE / Macro Brier | `0.3294 -> 0.0096` / `0.2113 -> 0.0524` | Per-class Platt scaling fitted strictly on val logits (`n = 16,106`) |
| **Open KB Retrieval** (`31` docs / `216` chunks) | Recall@5 / MRR@5 / Prec@5 | `0.9545` (`21/22`) / `0.8879` / `0.6455` | Proxy source-tag benchmark (`6.9 ms` mean); `Infiltration` related-only |
| **Safety & Human RAG Evaluation** | OOS / Injection / Human Labels | `14/14` / `5/5` / `0` (`pending_human_review`) | `185` relevance & `345` grounding rows awaiting human labels |
| **Automated Verification** | Pytest / Clean Clone / Vitest / Smoke | `66/66` / `57/57 unit` / `5/5` / `PASS` | `vite build` (`37` modules, `815ms`); live CUDA + Ollama smoke (`20.65s`) |

## Technology Stack
- **Backend:** Python 3.11–3.13, FastAPI, Uvicorn, Pydantic v2, PyTorch + TorchVision, FastEmbed (`BAAI/bge-small-en-v1.5`), NumPy, SciPy, scikit-learn, Pillow
- **LLM & Frontend:** Local Ollama (`llama3.2:3b`, `num_ctx=4096`), React 18, Vite 6, Vitest + React Testing Library
- **CI & Packaging:** GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)), split core/dev requirements, non-root CPU [Dockerfile](Dockerfile) *(static-verified; `docker build` unverified locally)*

## Repository Structure
```text
├── .github/workflows/ci.yml # CPU unit pytest, RAG schema check & frontend Vitest/build CI
├── Dockerfile               # Non-root CPU container (mounts models/outputs, external Ollama URL)
├── app/                     # FastAPI routes, classifier, Grad-CAM/Grad-CAM++, retriever, RAG
├── frontend/                # React 18 + Vite ChatGPT-style interface & Vitest suite
├── evaluation/              # KB builder, v2 human RAG review sheets & external-val templates
├── training/                # Modular validation-AUROC DenseNet121 trainer & CLI runner
├── notebooks/               # Notebooks 01–11 (exploration, splits, NB03 training, NB05 XAI, RAG)
├── scripts/                 # Server launchers, KB builders/evaluators, smoke tests & setup check
├── knowledge_base/          # Source registry, 31 open docs, processed chunks & 216x384 index
├── tests/                   # 66 marker-isolated unit & artifact-gated pytest checks
└── docs/                    # Architecture, model card, testing, governance, weight & demo guides
```

## Setup, Run & Test
1. **Install Python (`3.11–3.13`) & Frontend Packages:** Install PyTorch (CPU or CUDA index matching your hardware—`torchaudio` is not needed) plus split core/dev requirements:
   ```powershell
   py -3.13 -m venv .venv-1
   .venv-1\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
   cd frontend && npm ci && cd ..
   ```
2. **Acquire Non-Git Assets:** Place trained weights (`models/checkpoints/best_model.pth`), split metadata (`data/processed/disease_classes.json`), and thresholds/calibration outputs (`outputs/evaluation/optimal_thresholds.json`, `outputs/calibration/`) locally (all gitignored; see [docs/MODEL_WEIGHTS_DISTRIBUTION.md](docs/MODEL_WEIGHTS_DISTRIBUTION.md) & [docs/DATA_GOVERNANCE.md](docs/DATA_GOVERNANCE.md)). The `216`-chunk open index (`knowledge_base/vector_index/`) is already tracked. Copy `.env.example` to `.env` if needed and pull `ollama pull llama3.2:3b`.
3. **Run Locally** (see [docs/HOSTED_DEMO_EVALUATION.md](docs/HOSTED_DEMO_EVALUATION.md) for container/deployment tradeoffs):
   ```powershell
   .venv-1\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   cd frontend && npm run dev
   ```
4. **Run Tests ([docs/TESTING.md](docs/TESTING.md)):**
   ```powershell
   python -m pytest -v -m "unit" tests               # Clean-clone offline unit suite (57 tests)
   python -m pytest -v -m "unit and not torch" tests     # Pure-Python/NumPy unit suite without PyTorch
   python -m pytest -v tests                           # Full workstation suite (66 tests w/ artifacts & Ollama)
   cd frontend && npm test -- --run && npm run build && cd ..
   python scripts/evaluate_human_rag.py --strict-validation
   ```

## Limitations & Responsible Use
- Not externally clinically validated across hospitals ([docs/EXTERNAL_VALIDATION_LIMITATIONS.md](docs/EXTERNAL_VALIDATION_LIMITATIONS.md)).
- Calibrated probabilities reflect NIH ChestX-ray14 retrospective prevalence and remain unreliable on rare labels (`Hernia n=34`, `Pneumonia` AUPRC `0.0353`).
- Grad-CAM / Grad-CAM++ show coarse `7x7` gradient sensitivity regions—never lesion segmentation or causal proof.
- Human RAG relevance (`185` rows) and grounding (`345` rows) reviews are `pending_human_review` (`0` labels).

## License & Acknowledgements
Original code and documentation are released under the **MIT License** ([LICENSE](LICENSE)). Third-party datasets (NIH ChestX-ray14), `Llama 3.2 Community License`, `BAAI/bge-small-en-v1.5`, U.S. NLM/NHLBI/NCI public-domain texts, and `CC BY` PMC articles remain under their respective terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
