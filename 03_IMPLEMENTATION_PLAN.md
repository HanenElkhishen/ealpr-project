# EALPR — Implementation Plan

## 1. Delivery Strategy

Build EALPR in controlled stages. Complete and test one stage before starting the next. The first milestone is a reliable local recognition pipeline; Streamlit, database, Telegram, and AI Assistant are added around that shared core.

Development environment: **Google Colab for YOLO training, VS Code on the local device for the application**. Final weights, class mapping, and metrics are downloaded from Colab into the local `models/` folder; the demo must not depend on Colab or Drive.

## 2. Stages

### Stage 0 — Project Setup and Decisions

**Tasks**
- Confirm operating system and Python version.
- Create the VS Code project folder and virtual environment.
- Initialize Git and `.gitignore`.
- Create the base package structure.
- Review the dataset folder structure, annotation formats, and class names.
- Record the Colab notebook names, Drive checkpoint location, local artifact filenames, expected input/output formats, submission date, and owner for every stage.

**Exit checks**
- The project opens in VS Code.
- The virtual environment activates.
- A minimal Python script runs.
- Git ignores `.env`, datasets, uploaded images, model weights, SQLite files, and caches.
- Dataset inventory is documented without changing raw files.

### Stage 1 — Dataset Audit and Preparation

**Tasks**
- Download or access the EALPR dataset.
- Inventory images, labels, classes, and annotation formats.
- Verify image-label pairs.
- Identify missing, empty, malformed, and out-of-range annotations.
- Normalize character labels consistently (including Unicode normalization where relevant).
- Create reproducible train/validation splits.
- Keep external test images separate from training and validation.

**Exit checks**
- Dataset counts are generated from actual files.
- Invalid annotations are reported and handled by documented rules.
- Character classes are verified against the dataset.
- No external test image is included in training or model selection.
- Raw data remains unchanged.

### Stage 2 — Plate Detector

**Tasks**
- Prepare YOLO-format plate bounding-box data.
- Train or fine-tune the selected plate detector.
- Save training configuration and model artifact.
- Evaluate on held-out validation data.

**Exit checks**
- Training completes or a documented blocker is reported.
- The saved model loads successfully.
- Precision, Recall, mAP50, and mAP50-95 are calculated from actual predictions and labels.
- Sample predictions are visually inspected.
- No performance value is invented.

### Stage 3 — Character Detector

**Tasks**
- Prepare plate crops and character bounding-box annotations.
- Split by source plate/image to reduce leakage between train and validation.
- Train the character detector.
- Evaluate character localization.

**Exit checks**
- The saved model loads successfully.
- Detection metrics and character-count behavior are reported.
- Predictions are inspected on held-out plates.
- No test data is used to tune the model.

### Stage 4 — Character Classifier

**Tasks**
- Prepare individual character crops and labels.
- Verify the supported class mapping.
- Train the character classifier.
- Evaluate top-1, top-5, and per-class performance.

**Exit checks**
- The saved classifier loads successfully.
- Class-index mapping is saved with the model.
- Evaluation uses held-out data.
- Confusing classes are documented using actual results.

### Stage 5 — End-to-End Inference Pipeline

**Tasks**
- Load the three trained model artifacts.
- Implement plate detection, crop extraction, character detection, character cropping, classification, and reconstruction.
- Verify the correct character ordering using labelled Egyptian plate examples.
- Return structured success/failure responses.
- Add annotated-image output.

**Exit checks**
- One image can pass through the complete pipeline.
- No-plate and incomplete-character cases return explicit statuses.
- Reconstruction is checked against manually verified examples.
- End-to-end exact match and character-level metrics are computed only when ground truth exists.
- The pipeline is callable without Streamlit or Telegram.

### Stage 6 — Database and Image Records

**Tasks**
- Create SQLite schema and repository functions.
- Save each inference attempt, including failures.
- Store image paths safely.
- Store timestamp, source, model version, status, plate text, and available confidence.
- Add record retrieval and filtering.

**Exit checks**
- A successful recognition creates one record.
- A failed recognition also creates a record.
- Records can be retrieved by ID and listed by date.
- Database operations have tests.
- Uploaded images are not publicly exposed.

### Stage 7 — Streamlit Multi-page Application

**Tasks**
- Build Dashboard.
- Build single-image Recognition page.
- Build History and Record Details.
- Build dashboard analytics and CSV export.
- Do not build the AI Assistant page yet; it is added in Stage 9 with its service.
- Show integration status in the sidebar; no separate Settings page.
- Connect pages only through application/service modules.

**Exit checks**
- One image can be uploaded and processed.
- The annotated result and status are displayed.
- The record appears in History.
- Dashboard metrics match direct database queries.
- Invalid images show a useful error and do not crash the app.
- UI code does not duplicate inference logic.

### Stage 8 — Telegram Bot

**Tasks**
- Create the bot and configure its token through an environment variable.
- Implement `/start`, one-image recognition, `/last`, `/today`, and `/stats` where supported.
- Call the shared recognition service.
- Save `source = telegram`.
- Handle download and processing failures.
- Run the bot separately from Streamlit in local development.

**Exit checks**
- One image sent to the bot produces a response.
- The result is saved in the same database as Streamlit.
- Streamlit History can display Telegram-originated records.
- Bot token is not present in source control or logs.

### Stage 9 — AI API Assistant

**Tasks**
- Use `MODEL_NAME = "qwen/qwen3.8-27b"` through the Groq API free tier (`GROQ_API_KEY` in the environment). Define a small allowlist of supported questions and deterministic intent routing to analytics operations.
- Implement database queries for those operations.
- Send only the necessary structured results to the selected AI API.
- Add clear behavior for missing or insufficient data.
- Keep API credentials in environment variables.
- Add timeout and error handling.

**Exit checks**
- Assistant answers supported questions using real query results.
- Counts and rates are calculated by Python/SQL, not guessed by the LLM.
- Unsupported questions receive a clear limitation message.
- The assistant does not execute arbitrary SQL.
- Only the cropped plate image is sent to Groq on explicit AI Review; full car images and analytics plate numbers are not sent by default.

### Stage 10 — External Testing and Evaluation

**Tasks**
- Finalize and label the separate external test set that was collected early in parallel; do not start collecting it only now.
- Manually verify the correct plate string for each image.
- Keep this dataset separate from training and model selection.
- Run the final pipeline and save predictions.
- Compare predictions with ground truth.
- Review failure cases and produce a concise evaluation report.

**Exit checks**
- Every scored image has verified ground truth.
- Report exact-match accuracy, character accuracy, and edit distance where applicable.
- No-plate detections and failed reads count as failures.
- Results include sample size and test conditions.
- No unsupported claims are made about real-world accuracy.

### Stage 11 — Final QA and Delivery

**Tasks**
- Run all tests.
- Check installation from a clean environment.
- Review README and setup instructions.
- Review `.gitignore` and repository for secrets or private images.
- Prepare a demo script and explain architecture, model roles, limitations, and evaluation.

**Exit checks**
- A clean setup can run the application by following the README.
- Streamlit, Telegram, and AI Assistant behavior is demonstrated.
- Database records are consistent across both input channels.
- Actual evaluation results and limitations are documented.

## 3. Priority Order

If time is limited, preserve this order:

1. Working and evaluated three-model inference pipeline.
2. Database persistence and Streamlit single-image workflow.
3. Recognition history and basic dashboard.
4. Telegram Bot using the shared service.
5. AI API Assistant for a small set of database-backed questions.
6. Additional charts, styling, and optional enhancements.

Do not sacrifice ground-truth evaluation, secure secret handling, or honest reporting to add optional features.

## 4. Testing Strategy

- Unit tests for image validation, reconstruction, database repository, analytics queries, and response statuses.
- Pipeline tests with small local fixtures or mocked model outputs.
- Integration tests for the recognition service.
- Streamlit and Telegram smoke tests.
- AI Assistant tests with a mocked API response.
- Tests must not require real API calls or expose secrets.
- Use fixed test fixtures and never tune the final evaluation set.

## 5. Progress Tracking

Maintain `PROGRESS.md` with:
- Current stage.
- Completed tasks.
- Commands executed and real outputs.
- Test status.
- Decisions and assumptions.
- Blockers and next permitted task.

A stage is complete only after its exit checks pass and the user explicitly approves moving forward.

## 6. Schedule, Ownership, and Handoff Gates

Before Stage 0 approval, fill in: submission date, date for every stage, owner/reviewer for every stage, and which work runs in parallel. External test images are collected and manually labelled early, in parallel with training, then frozen before final evaluation; do not leave collection until Stage 10.

Each Colab training stage (2–4) is complete only when its artifact is downloaded to the local `models/` folder, loads in the VS Code environment on CPU, and its metrics/config are saved with it. Stage 5 additionally requires `ealpr_char_classes.json` to match the classifier order exactly (17 letters + 10 Arabic-Indic digits).

Cut order if time is tight: separate Analytics/Settings pages, extra charts, Telegram `/today`, AI free-text questions beyond the allowlist. Never cut the shared pipeline, history saving, Telegram photo flow, Groq AI Review/allowlist assistant, or ground-truth evaluation.

Groq timeout policy: `GROQ_TIMEOUT_SECONDS=90`, `GROQ_MAX_RETRIES=2`, `reasoning_effort="none"`, `temperature=0.2`, and `max_completion_tokens=256`. Resize/compress the plate crop to at most 1280 px wide JPEG before base64 encoding. Retry only timeout/connection/5xx failures with short backoff; on `429`, respect `Retry-After` only if it is at most 60 seconds, otherwise set `ai_status="rate_limited"` on the existing record; it is not a fifth record status. Never retry auth/model/validation errors. Save the YOLO record before calling Groq, show a spinner in Streamlit and a typing/interim message in Telegram, then update the same record with the Groq result.

Accuracy priority: follow `05_ACCURACY_AND_OVERFITTING.md` for split discipline, early stopping, augmentation limits, metrics, and locked external testing.
