# MedAgent Model Weights Distribution & Governance Policy

## 1. Local Checkpoint Inventory (Not Committed to Git)

All PyTorch checkpoints remain excluded from ordinary Git tracking (`*.pth`, `models/` in `.gitignore`) because Git object history is poorly suited for binary weights and derivative model redistribution requires explicit legal and clinical-disclaimer governance:

| Local Path (Gitignored) | Role | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| `models/checkpoints/best_model.pth` | Production baseline (`Epoch 1`, `val_loss=0.976270`) | `84,475,359` | `7C616DEB7E5427813BAEB9C455B8A29D9E0D3303BEB93E5878FE2A4C0A935AA6` |
| `models/final_densenet121.pth` | Exploratory checkpoint (`Epoch 6`, near `val_auc` peak) | `28,464,179` | `647D1EA7DFFD93AC47139A74E0A83B0023347DD91472651B07BD1696B49BDCE9` |

---

## 2. Legal & Licensing Assessment for Redistribution

1. **Source Code License (`LICENSE`):** Repository Python, JavaScript, and documentation authored by the project owner are licensed under the **MIT License**, explicitly excluding model checkpoints and third-party datasets.
2. **NIH ChestX-ray14 Terms (`Wang et al., 2017`):** NIH Clinical Center released ChestX-ray14 publicly (CC0 public domain dedication on NIH Box), accompanied by strict academic attribution requirements (`CVPR 2017`) and explicit warnings that labels were automatically text-mined (~90% precision) and **never cleared for clinical care**.
3. **TorchVision ImageNet Initialization:** Weights fine-tune `torchvision`'s DenseNet121 backbone (`BSD-3-Clause`), requiring preservation of PyTorch/TorchVision copyright notices ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).
4. **Public Safety & Policy Decision (`Owner Review Required`):** While NIH ChestX-ray14 permits derivative research artifacts when non-clinical disclaimers and attributions are retained, automatically publishing executable medical screening weights to public mirrors without explicit institutional/owner approval introduces misuse risk (`Mean ECE = 0.3294` uncalibrated; external generalization untested). **Therefore, pre-trained `.pth` binaries are NOT publicly hosted here without owner authorization.**

---

## 3. Option A — Reproducing Checkpoints Locally from Authorized NIH Data (Default Path)

1. Download **NIH ChestX-ray14** (`images_001`–`images_012` PNG archives) from the official NIH Box portal or authorized Kaggle mirror into `data/raw/images/` alongside the tracked `data/raw/*.csv` / `*.txt` split manifests.
2. Execute Notebook 02 (`notebooks/02_data_preprocessing.ipynb`) to generate patient-disjoint `data/processed/{train,validation,test}_metadata.csv` and `disease_classes.json`.
3. Train deterministically using either the repaired Notebook 03 (`notebooks/03_model_training.ipynb`) or the modular CLI trainer (`training/densenet_trainer.py`):
   ```powershell
   python scripts/train_densenet_experiments.py --run-experiments --learning-rates 1e-4 --epochs 10 --batch-size 32 --seed 42 --num-workers 4
   ```
4. Compute validation-only thresholds (`outputs/evaluation/optimal_thresholds.json`) and Platt calibration (`outputs/calibration/`) using `notebooks/04_model_evaluation.ipynb` and `scripts/run_calibration.py`.

---

## 4. Option B — Optional Checksum-Verified GitHub Release Workflow (Owner-Authorized)

If the repository owner elects to host research-only weights via **GitHub Releases** (never raw Git history):
1. Strip optimizer states to publish minimal weights or include checkpoint spec (`architecture=densenet121`, `in_channels=1`, `num_classes=15`, `normalize=[0.5]/[0.5]`, `classes_order=data/processed/disease_classes.json`), accompanying non-clinical disclaimer text, and `SHA256SUMS.txt`.
2. Users downloading a release asset must verify integrity before loading:
   ```powershell
   Get-FileHash -Algorithm SHA256 models\checkpoints\best_model.pth
   # Must match 7C616DEB7E5427813BAEB9C455B8A29D9E0D3303BEB93E5878FE2A4C0A935AA6 (for Epoch 1 baseline)
   ```
