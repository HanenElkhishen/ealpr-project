# Progress

## Current gate
Gate B — dataset audit and Colab notebook preparation. Files ready; waiting for the user to run notebook 01 in Colab and reply APPROVED before training.

## Approved decisions
- Repository: https://github.com/HanenElkhishen/ealpr-project
- Operating system: Windows. Project uses Python 3.11.9 (never 3.14).
- Dataset: EALPR from Kaggle `mahmoudgafar22/ealpr-master`. Raw files are immutable.
- Classes: exactly 17 Arabic letters + 10 Arabic-Indic digits = 27. Primary `plate_text` uses Arabic-Indic digits.
- Split seed: 42. Split before augmentation; group character data by source plate.
- Baseline models: pretrained YOLOv8n plate detector, YOLOv8n character detector, YOLOv8n-cls classifier.
- Epochs are maximums controlled by early stopping and `best.pt`.
- Crop margin starts at 5% and is validated.
- `overall_confidence` stays `None` until a defensible calibrated formula exists; show per-character confidence.
- Uploads: JPG, JPEG, PNG, WebP, max 10 MB.
- Groq availability and API key checked in Gate E, not earlier. Timeout 90 s with limited retries.
- Groq is not the primary OCR engine. YOLO reads plates. Groq explains analytics and, only on explicit AI Review, reviews the plate crop as a second opinion.
- `rate_limited` is only `ai_status`, not a fifth record status.
- External test images are collected early in parallel and locked; never used for training or tuning.
- Accuracy and overfitting rules: `05_ACCURACY_AND_OVERFITTING.md` (top priority).
- Reduced scope follows `EMERGENCY_24H_PLAN_AR.md`:
  - Submission date: 2026-12-29. Solo work.
  - Streamlit pages: Read Plate, History, Dashboard & How It Works only. No separate AI Assistant page.
  - Telegram bot private, runs locally from the user's device. Commands: `/start`, photo reading, `/last`, `/stats` if time allows.
  - Final demo: public Streamlit link (Streamlit Community Cloud). Local SQLite is the main record store.

## Gate A — done
- Stage 0 setup: `.venv` (Python 3.11.9), package structure, `.gitignore`, `.env.example`, `models/README.md`.
- Emergency plan accepted.

## Gate B — files prepared (not yet run in Colab)
- `scripts/audit_and_split.py` — dataset audit, leakage-safe split (seed 42, grouped by source plate, near-duplicate dhash merge, rare-class plates forced to train), builds plate detector, character detector, and character classifier datasets, writes reports and `ealpr_char_classes.json`. Supports `--splits-from` to rebuild from the committed split.
- `scripts/colab_helpers.py` — GPU check, repo clone/pull, dataset download (kagglehub / Kaggle Secrets / zip), dataset rebuild.
- `notebooks/01_dataset_audit_and_splits.ipynb` — Gate B notebook (GPU check, download, audit, split, build, zip reports).
- `notebooks/02_train_plate_detector.ipynb`, `03_train_char_detector.ipynb`, `04_train_char_classifier.ipynb` — prepared for Gate C, do not run before approval.
- `tests/test_audit_and_split.py` — synthetic fixture test for audit, split grouping, duplicate same-split, rare class in train, rebuild.

## Commands run and results (local, Gate B)
- `.venv/Scripts/python.exe -m pytest tests -q` → `1 passed`.
- `.venv/Scripts/python.exe -m ruff check scripts tests` → `All checks passed!`.
- Notebook JSON validated: 01 = 9 cells, 02 = 7, 03 = 7, 04 = 8.

## Decisions and assumptions
- Reference dataset layout was taken from the public EALPR repository tree (GitHub `ahmedramadan96/EALPR`). Real counts must come from notebook 01 output on the Kaggle copy; no final counts are claimed yet.
- Local reference counts (GitHub tree, not a project run): 2087 vehicle images, 2088 vehicle label files including `classes.txt`, 2069 plate crops, 10505 character crops, 1984 character label files including `classes.txt`, 27 classes. Character class `٠` appears once.
- Notebooks clone the repo from GitHub, so Gate B work is committed and pushed before Colab runs.

## Blockers and next permitted task
- User runs notebook 01 in Colab with T4 GPU, downloads `ealpr_stage1_reports.zip`, unzips into `reports/stage1_audit/`, commits and pushes, and reports the actual audit output.
- Next permitted task: Gate C (training notebooks 02–04) only after Gate B is approved.
