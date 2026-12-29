# MedAgent Testing & Clean-Clone Verification Guide (`docs/TESTING.md`)

**Test Configuration:** `pytest.ini` (`testpaths = tests`, `pythonpath = .`, `addopts = --strict-markers -ra`)  
**Total Discovered Backend Tests:** **`66`** tests across `10` modules under `tests/`

---

## 1. Test Marker Taxonomy & Environment Requirements

All tests are classified via strict `pytest.ini` markers so fresh-clone environments, CPU CI runners (`.github/workflows/ci.yml`), and local workstations can separate self-contained synthetic tests from artifact-, GPU-, HuggingFace-, and Ollama-dependent checks cleanly without hiding skips or weakening assertions:

| Requirement / Service | Pytest Marker | Count | Behavior When Absent | Notes |
|---|---|---:|---|---|
| **Self-contained unit & mocked API/pipeline** | `unit` | `57 / 66` | Always runs (no skip when `torch` present) | Uses `tests/conftest.py::synthetic_workspace` (CPU DenseNet121 weights in `tmp_path`, `224x224` phantom PNG, 6-chunk synthetic 384-d KB, `DeterministicMockEmbedder`). |
| **Pure-Python / NumPy unit (no PyTorch)** | `unit and not torch` | `37 / 66` | Non-torch envs run **`34`** tests + skip **`3`** module-level `torch` imports cleanly | Covers calibration math, external label mapping, governance checks, human RAG schemas/metrics, KB builder, RAG guardrails, and offline retriever tests. |
| **Multi-component integration** | `integration` | `19 / 66` | API routes run via `synthetic_workspace`; local-artifact/service checks skip if absent | Covers 10 FastAPI `TestClient` checks (`unit` + `integration`) plus local artifact, FastEmbed, and Ollama checks. |
| **PyTorch (`torch` / `torchvision`)** | `torch` | `23 / 66` | `pytest.importorskip("torch")` or `-m "not torch"` skips cleanly | CPU-compatible across `test_api.py`, `test_classifier.py`, `test_training_pipeline.py`, and pipeline integration. |
| **CUDA GPU (`torch.cuda`)** | `gpu` | `1 / 66` | Skips cleanly if CUDA GPU or local checkpoint/image missing | Verifies real DenseNet121 CUDA inference + Grad-CAM on `models/checkpoints/best_model.pth`. |
| **Untracked local artifacts (`models/`, `data/processed/`, `outputs/`, `backups/`)** | `artifacts` | `7 / 66` | Explicitly `SKIPPED` listing exact missing paths | Covers NB09 checkpoint parity, transform audit, frozen calibration outputs, local threshold alignment, NB10 export scripts, and gitignored KB backups. |
| **Live FastEmbed ONNX model (`BAAI/bge-small-en-v1.5`)** | `fastembed` | `1 / 66` | Skips only if index missing or HuggingFace cache/download fails offline | Offline tracked-index cosine tests run separately under `unit`. |
| **Live Ollama (`localhost:11434`, `llama3.2:3b`)** | `ollama` | `1 / 66` | Skips when `GroundedAnswerGenerator.check_health()` reports Ollama unreachable | Probes Ollama over the exact application HTTP transport (`has_ollama_server()`). |

---

## 2. How Clean-Clone Isolation Works (`tests/conftest.py`)

`tests/conftest.py` resolves repository paths relatively via `PROJECT_ROOT` and isolates unit/API tests using:
1. **`synthetic_xray_png_bytes`:** Deterministic in-memory `224x224` grayscale phantom PNG (`"L"` mode), requiring zero NIH ChestX-ray14 files.
2. **`DeterministicMockEmbedder`:** Topic-aligned `384`-d L2-normalized offline embedder replacing HuggingFace downloads in unit, pipeline, and FastAPI tests.
3. **`synthetic_workspace` (session-scoped `tmp_path_factory`):** Builds an isolated temporary workspace in `tmp_path` (CPU DenseNet121 weights when `torch` is installed, 15 NIH classes, F1 & Platt JSONs, phantom PNG, and a clean 6-chunk `384`-d NLM/NHLBI/PMC index).

---

## 3. Clean-Clone, Non-Torch & Workstation Test Commands

```powershell
# 1. Fresh Clone / CI Unit Suite (no weights, NIH dataset, outputs, or internet required)
$env:HF_HUB_OFFLINE = "1"
python -m pytest -v -m "unit" tests

# 2. Pure-Python / Non-PyTorch Unit Suite (cleanly skips PyTorch modules via importorskip)
python -m pytest -v -m "unit and not torch" tests

# 3. Full Workstation Suite (models/, data/processed/, outputs/, GPU, FastEmbed, Ollama live)
$env:HF_HUB_DISABLE_XET = "1"
python -m pytest -v tests

# 4. Frontend Tests & Production Build
cd frontend; npm test -- --run; npm run build; cd ..

# 5. Setup, Human RAG Schema & Retrieval Benchmarks
python scripts/check_setup.py --allow-ollama-offline
python scripts/evaluate_human_rag.py --strict-validation
python scripts/evaluate_kb_retrieval.py

# 6. Live End-to-End Smoke Suite (with uvicorn backend + Vite preview + Ollama running)
python scripts/smoke_test.py --require-ollama
```

---

## 4. Clean Non-Torch Virtualenv & Clean-Clone Notes

- Verified installing all `142` non-torch packages from `requirements.txt` + `requirements-dev.txt` into an isolated Python `3.13.1` virtualenv (`pip check` -> `0` broken dependencies; `pytest -v -m "unit and not torch" tests` -> `34 passed, 3 skipped, 7 deselected`).
- Note on live Ollama tests in proxied/sandboxed shells: when an outbound proxy intercepts `localhost:11434`, `test_live_ollama_generation_when_service_available` cleanly reports `SKIPPED` (`1 skipped`), whereas direct execution against host Ollama executes all live generation checks (`smoke_test.py --require-ollama`).
