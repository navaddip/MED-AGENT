# Sample X-Ray Analysis Reports (`docs/sample_reports/`)

All sample outputs tracked in this directory use **non-PII inputs** (a synthetic 224×224 chest phantom image or reference metadata from `outputs/validation/end_to_end_example.json`) and **do not contain real patient health information**.

## Included Artifacts

- [sample_synthetic_phantom_report.json](sample_synthetic_phantom_report.json): Live FastAPI `POST /analyze` JSON output generated against `http://127.0.0.1:8000` (`cuda`, `best_model.pth`, Ollama `llama3.2:3b`, `explain_method=gradcam++`).
  - **Top prediction**: `No Finding` (`0.7170`, positive against threshold `0.25`)
  - **Attribution**: `Grad-CAM++` on `model.features.denseblock4` (`hooks_cleaned: true`, overlay saved to [sample_synthetic_phantom_gradcam_pp.png](sample_synthetic_phantom_gradcam_pp.png))
  - **Cited synthesis**: Returned validated citations `['S1', 'S2', 'S4']` anchored to MedlinePlus Pleural Effusion chunks.
- **NIH Public Test Reference Schema**: See `outputs/validation/end_to_end_example.json` locally (gitignored with `outputs/`), which records the verified Notebook 09 run on NIH ChestX-ray14 sample `00000076_000.png` (`Cardiomegaly = 0.9191`, thresholded positives `["Effusion", "Atelectasis", "Fibrosis"]`).
