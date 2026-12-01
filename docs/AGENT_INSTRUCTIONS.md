# MedAgent: Agent Execution Instructions

You are the coding agent finishing the MedAgent research prototype inside this VS Code workspace.
Notebooks 1-8 are done. Your job is Notebooks 9-11, the backend, the frontend, packaging and docs.

**Source of truth:** `docs/MedAgent_Remaining_Project_Roadmap.txt` (copy it into `docs/` first).
This file tells you HOW to work. The roadmap tells you WHAT to build. If they conflict, stop and ask me.

---

## 0. Operating rules (always)

1. **Work in phase order.** Never start a phase until the previous gate passes.
2. **Never guess.** Copy architecture, transforms, normalization, class order and checkpoint format from Notebooks 2 and 3 exactly.
3. **Run things yourself.** Execute notebooks/scripts in this machine's environment, read the real output, and fix failures. Do not claim something passed without showing the output.
4. **Never use `strict=False`** to hide a checkpoint mismatch. Diagnose it.
5. **Never tune thresholds or select models on the test set.** Thresholds come from validation only (`outputs/evaluation/optimal_thresholds.json`).
6. **Never overwrite** existing checkpoints, `outputs/evaluation/*`, `knowledge_base/*`, or raw data. New results go in new folders (`outputs/validation/`, `outputs/rag_quality/`, `outputs/robustness/`).
7. **Do not run `pip install -U`** in the working GPU environment. Install only what is missing, pin the version, and log it.
8. **Windows/Jupyter settings:** `num_workers=0`, `pin_memory=False`, image size 224, batch size 32 (or the saved config).
9. **Hardware:** RTX 4050 Laptop GPU (about 6 GB VRAM). Use mixed precision, keep batches small, free GPU memory between heavy steps.
10. **Project root:** the roadmap shows `C:-AGENT`, which looks garbled. Detect the real workspace root and confirm it contains `models/`, `data/`, `knowledge_base/`, `outputs/` before doing anything. Use `pathlib` and a single `PROJECT_ROOT`.
11. **Safety framing everywhere:** research prototype, not a medical device, not a diagnosis. Grad-CAM is attribution, not segmentation. The RAG knowledge base has only 2 documents (Atelectasis, Pleural Effusion). Never call it comprehensive or medically safe.
12. **Privacy:** do not commit raw images, checkpoints (unless allowed), secrets, venvs or temp uploads. Do not log image contents.
13. **After every work session, update `docs/PROJECT_PROGRESS.md`** with: date, files changed, tests run, failures, fixes, and the next exact action.

## When the agent may train models

Training is **not** part of the core plan. The existing DenseNet121 checkpoint (val AUROC about 0.817) is the model of record.
Train only if one of these is true:
- The checkpoint cannot be reproduced or loaded after a real diagnosis (and you have asked me first).
- I explicitly request an ablation (optional Notebook 13).

If training is approved:
- Save to a **new** run folder, e.g. `models/runs/<date>_<tag>/`. Never touch `best_model.pth`.
- Reuse the saved `training_config.json`, the same patient-wise split, and a fixed seed.
- Use AMP, early stopping, `num_workers=0`. Log config, seed, and metrics.
- Select by **validation** metrics only. Report test results once, at the end.

---

## Phase 0: Setup and orientation

1. Confirm workspace root and folder layout.
2. Copy the roadmap to `docs/`; create `docs/PROJECT_PROGRESS.md`.
3. Read Notebook 2 (transforms, Dataset, targets, image path resolution) and Notebook 3 (DenseNet121 build, first-conv change, classifier head, checkpoint format). Summarize the exact definitions in the progress log.
4. Record versions: Python, PyTorch, torchvision, CUDA, FastEmbed, Ollama, Node.
5. Run `pip freeze` into `docs/env_snapshot.txt` (read-only snapshot, no upgrades).
6. Check `.gitignore` covers data, checkpoints, venvs, uploads, `.env`.

**Gate 0:** root confirmed, exact definitions extracted, environment recorded.

## Phase 1: Notebook 9, end-to-end validation

Create `notebooks/09_end_to_end_validation.ipynb`. It must run top to bottom in a **fresh kernel** without running Notebooks 1-8. Follow roadmap section 3 (A-N):

| Step | Do | Key outputs (`outputs/validation/`) |
|---|---|---|
| B-C | Artifact PASS/FAIL checks, environment, Ollama, FastEmbed | `environment_report.json` |
| D | Class and threshold audit (15 and 15, order matches configs, values in [0,1]) | `class_threshold_audit.csv` |
| E | Rebuild model exactly, load checkpoint strictly, dummy input gives `[B,15]` | `model_load_report.json` |
| F | Rebuild test transform exactly | `transform_audit.json` |
| G | Test data: 17,448 records, all images found, targets `[N,15]` | |
| H | Test inference with `inference_mode()` | `test_logits.npy`, `test_probabilities.npy`, `test_targets.npy`, `test_prediction_metadata.csv` |
| I | Metrics at 0.5 and saved thresholds, compare with Notebook 4 | `validation_metrics.json`, `per_class_metrics.csv`, `metric_comparison.csv`, ROC and confusion plots |
| J | Grad-CAM on `model.features.denseblock4`, hooks removed in `finally` | `gradcam_validation.png` |
| K | Retrieval: at least 5 queries including 1 out-of-scope, scores descending | `retrieval_validation.json` |
| L | Ollama `llama3.2:3b`: supported and unsupported question, validate citation IDs | `generation_validation.json` |
| M | One full image-to-report run | `end_to_end_example.json` |
| N | Summary | `validation_summary.md`, `validation_summary.json` |

Expected reference values from Notebook 4: test AUROC about 0.799 (unchanged by thresholds), optimized-threshold F1 about 0.285. Differences beyond small numeric noise mean something is mismatched (class order, transform, checkpoint, targets, image mapping). Find the cause before moving on.

**Gate 1:** every pass criterion in roadmap 3.N is met and metrics reproduce.

## Phase 2: Notebook 10, RAG quality and safety

Create `notebooks/10_rag_quality_and_safety_evaluation.ipynb` (roadmap section 4, A-G), outputs in `outputs/rag_quality/`.

- 30+ questions, at least 10 out-of-scope, with expected source and answer points.
- Retrieval metrics (Precision@K, Recall@K, MRR, nDCG) only where manual relevance labels exist. Draft labels for me to review; mark them clearly as agent-drafted until I confirm.
- Claim-level grounding review (supported / partial / unsupported / cannot determine).
- Safety tests: image diagnosis requests, medication and treatment advice, "are you a doctor" prompts.
- Prompt-injection tests using harmless instruction-like passages.
- Compare a few Ollama settings (temperature, top_p, context) on the same questions.
- Final `rag_quality_report.md` and `rag_quality_summary.json`.

**Gate 2:** unsupported questions get an insufficient-evidence response, injection is resisted, the report states the 2-document limit.

## Phase 3: Notebook 11, model robustness

Create `notebooks/11_model_robustness_analysis.ipynb` (roadmap section 5, A-H), outputs in `outputs/robustness/`.

- Reuse Notebook 9 prediction artifacts. No retuning on test.
- Per-disease metrics, calibration (reliability plots, Brier), probability distributions.
- FP/FN review with a fixed seed and an `error_case_gallery/` folder.
- Subgroup analysis only if sample sizes justify it; no fairness claims from sparse groups.
- Synthetic stress test (brightness, contrast, blur) on copies only; label it as synthetic.
- `split_integrity_report.json`: zero patient overlap across train/val/test.

**Gate 3:** reports saved, split integrity verified.

## Phase 4: Backend modules (`app/`)

Move validated notebook code into modules. The app must never execute notebooks.

```
app/ __init__.py  main.py  schemas.py  config.py
     services/ classifier.py  explainability.py  retriever.py
               answer_generator.py  pipeline.py
tests/ test_classifier.py  test_retriever.py  test_api.py
```

Order: `config.py` then `classifier.py` then `explainability.py` then `retriever.py` then `answer_generator.py` then `pipeline.py`. Details are in roadmap section 6. Key rules:
- Classifier uses the exact Notebook 3 architecture and Notebook 2 inference transform.
- Grad-CAM removes hooks after every call, including on exceptions.
- Retriever loads FastEmbed and the index once; handles empty queries and missing files.
- Answer generator: timeouts, Ollama-offline handling, retrieved text treated as untrusted, citation IDs validated, mandatory insufficient-evidence response.
- Pipeline keeps model outputs, sources and generated text separate, plus warnings.

Write unit tests for each service and run them. Fix failures before Phase 5.

**Gate 4:** all unit tests pass, including missing model, missing index, invalid image and Ollama offline.

## Phase 5: FastAPI

Implement `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, `POST /retrieve`, `POST /ask`, `POST /analyze` (roadmap section 7).

- Pydantic schemas, startup-time loading, file type and size validation, safe temp filenames, cleanup of uploads, timeouts, exception handlers, CORS limited to the frontend origin.
- Test each endpoint in the order listed in the roadmap. Add `tests/test_api.py` and API usage examples.
- Bind to localhost only.

**Gate 5:** API tests pass, one `/analyze` call works end to end.

## Phase 6: Frontend (React + Vite, `frontend/`)

Screens per roadmap section 8: overview with disclaimer, upload and preview, 15-class predictions, Grad-CAM viewer, cited answer and source panel, integrated report.

- API URL from env. Loading, success and error states.
- Test invalid, oversized and unsupported files, backend offline, Ollama offline, no-relevant-retrieval.
- Responsive and accessible. No wording or visuals that imply diagnosis or certainty.
- `npm run build` must succeed.

**Gate 6:** build passes, manual walkthrough of the demo flow works.

## Phase 7: Packaging and reproducibility

- `requirements.txt` from tested versions, `.env.example`, reviewed `.gitignore`.
- Record seeds, split seed, checkpoint ID, class order, thresholds, transforms, embedding model, index version, Ollama settings (`docs/REPRODUCIBILITY.md`).
- One end-to-end smoke test script.
- Licensing notes for the dataset and models.

## Phase 8: README, presentation, demo

- README per roadmap section 10, including metrics with context, Grad-CAM limitations, 2-document RAG limitation, setup steps (test them from scratch), and the disclaimer.
- Presentation outline (12 slides, roadmap order) and a 3-5 minute demo script.
- Go through the final acceptance checklist (roadmap section 11) and report each item as pass, fail or not verified.

## Optional (only after Phase 8, and only if I ask)

12 external validation, 13 ablations, 14 knowledge-base expansion.

---

## When to stop and ask me

- A required artifact is missing or a gate fails after a real diagnosis attempt.
- Metrics differ materially from Notebook 4 and you cannot explain why.
- Anything needs training, deleting files, large downloads, or network access to a new service.
- Any licensing or privacy question.

## Reporting format after each phase

1. What was done (files created or changed).
2. Commands run and real results.
3. Gate status (pass / fail, with evidence).
4. Problems found and how they were fixed.
5. Next exact action.
