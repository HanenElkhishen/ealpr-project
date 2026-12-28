# Progress

## Current stage
Stage 0 — Project Setup and Decisions. Tasks done; waiting for user APPROVED.

## Approved decisions
- Repository: https://github.com/HanenElkhishen/ealpr-project
- Operating system: Windows. Python 3.11.9 chosen for the project venv (default system Python is 3.14.2; 3.11 is used for YOLO/torch compatibility).
- Dataset: EALPR from Kaggle `mahmoudgafar22/ealpr-master`. Raw files are immutable.
- Classes: exactly 17 Arabic letters + 10 Arabic-Indic digits = 27. Primary `plate_text` uses Arabic-Indic digits.
- Split seed: 42. Split before augmentation; group character data by source plate.
- Baseline models: pretrained YOLOv8n plate detector, YOLOv8n character detector, YOLOv8n-cls classifier. Larger model only if validation results and time justify it.
- Epochs are maximums controlled by early stopping and `best.pt`.
- Crop margin starts at 5% and is validated.
- Confidence thresholds, duplicate handling, `low_confidence` rule, and ordering are tuned/verified on validation and labelled examples in the relevant stages.
- `overall_confidence` stays `None` until a defensible calibrated formula exists; show per-character confidence.
- Uploads: JPG, JPEG, PNG, WebP, max 10 MB.
- Groq availability and API key checked in Stage 9, not a Stage 0 blocker. Timeout 90 s with limited retries.
- Telegram commands: `/start`, `/last`, `/today`, `/stats`. Bot token and allowed chat IDs supplied in Stage 8.
- Groq is not the primary OCR engine. YOLO reads plates. Groq explains analytics and, only on explicit AI Review, reviews the plate crop as a second opinion.
- AI Assistant page is built in Stage 9 with its service, not in Stage 7.
- `rate_limited` is only `ai_status` on an existing record, not a fifth record status.
- External test images are collected early in parallel. Stage 10 finalizes labels and evaluates.
- Accuracy and overfitting rules: `05_ACCURACY_AND_OVERFITTING.md` (top priority).

## Stage 0 answers
- Submission date: 2026-12-29 (user said "tomorrow").
- Team: one member, owns all roles.
- Final demo: public Streamlit link (needs hosting decision before deployment; Telegram polling and persistent storage are open risks).
- Telegram bot: private to the team.

## Stage 0 tasks
- Confirmed OS (Windows) and Python version (3.11.9); created `.venv`.
- Base package structure created under `src/ealpr/`, plus `training/`, `models/`, `data/`, `database/`, `tests/`, `reports/`, `pages/`.
- `.gitignore` reviewed: ignores `.env`, datasets, uploads, weights, SQLite, caches.
- `.env.example` added with placeholder names.
- `models/README.md` added with required bundle list.
- Dataset inventory: not started; dataset download is Stage 1.

## Decisions and assumptions
- Python 3.11.9 used for the venv because the default 3.14.2 is very new for YOLO/torch dependencies.
- No packages installed yet in Stage 0.

## Blockers and next permitted task
- Next permitted task: Stage 1 (Dataset Audit and Preparation) only after user replies APPROVED.
- Schedule risk: the full 12-stage plan is not feasible by 2026-12-29. Plan needs scope agreement before Stage 1 starts.
- Public Streamlit hosting conflicts with local SQLite and local Telegram polling; hosting decision is needed before Stage 11.
