# Progress

## Current gate
Gate C complete (all three models + class mapping in `models/`, Notebook 04 finished: top1 0.9951, top5 0.9989, epochs_ran 18). Gate D built and verified with real models by the user's review, not yet approved. Next: Gate E (real Telegram + Groq) after explicit `APPROVED`. Gate B approved after notebook 01 ran and `reports/stage1_audit/` was committed (`b8fa1b5`).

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

## Gate B — approved (2026-12-28)
- Notebook 01 ran in Colab; reports committed and pushed at `b8fa1b5` (`reports/stage1_audit/`). `plate_splits.csv` and audit report are locked; do not regenerate the split.
- Audit numbers: 2087 vehicle images, 2087 labels, 2143 boxes, 0 invalid label lines, 51 multi-box files; 2069 plate crops; 1983 char label files (1952 valid, 10636 boxes, 5 empty, 1 invalid line `1981_license_plate_1.txt:7`); 72 plate crops without char labels; 10505 char crops parsed; 27 classes; rare class `٠` = 1 crop (plate `1981` forced to train).
- Splits: seed 42, 1840 groups, train 1670 / val 417 plate ids, 2087 rows, overlap 0. Duplicates: 4154 hashed, 2 unreadable, 59 exact pairs, 441 near pairs.
- Prepared: plate detector 1670/417; char detector 1584/406 (79 skipped); char classifier 8286/2219. `yarms`: `plate_data.yaml` 1 class `license_plate`, `char_data.yaml` 1 class `char`; `ealpr_char_classes.json` 27 classes in classes.txt order.
- Gate C fix before training: classifier class folders renamed to `NN_<class>` (e.g. `00_أ` ... `26_٩`) because Ultralytics/ImageFolder sorts folder names lexicographically, which would not match classes.txt order (`ھ` and digits). `colab_helpers.ordered_classifier_names` strips the prefix before comparing with `ealpr_char_classes.json`. Split and audit report are unchanged.

## Gate B — files prepared (initially)
- `scripts/audit_and_split.py` — dataset audit, leakage-safe split (seed 42, grouped by source plate, near-duplicate dhash merge, rare-class plates forced to train), builds plate detector, character detector, and character classifier datasets, writes reports and `ealpr_char_classes.json`. Supports `--splits-from` to rebuild from the committed split.
- `scripts/colab_helpers.py` — GPU check, repo clone/pull, dataset download (kagglehub / Kaggle Secrets / zip), dataset rebuild.
- `notebooks/01_dataset_audit_and_splits.ipynb` — Gate B notebook (GPU check, download, audit, split, build, zip reports).
- `notebooks/02_train_plate_detector.ipynb`, `03_train_char_detector.ipynb`, `04_train_char_classifier.ipynb` — prepared for Gate C, do not run before approval.
- `tests/test_audit_and_split.py` — synthetic fixture test for audit, split grouping, duplicate same-split, rare class in train, rebuild.

## Gate B fixes before training (2026-12-28)
- `colab_helpers.download_dataset()`: a successful kagglehub download returns its path immediately and never asks for Kaggle secrets after that.
- Character detector is one class `char`: `yolo_char/data.yaml` has `nc: 1` / `0: char`, all character detector labels use class 0. The 27 classes are only for the character classifier (`ealpr_char_classes.json`).
- Notebook 01 packs YAML files as `yamls/plate_data.yaml` and `yamls/char_data.yaml` (no name clash).
- Notebook 04 calls `colab_helpers.assert_classifier_classes(check.names, expected_classes)` after loading the saved model; it fails loudly if the order differs from `ealpr_char_classes.json`.
- Emergency maximums: plate detector epochs=50 patience=12; char detector epochs=40 patience=10; classifier epochs=30 patience=8 imgsz=160. Pretrained weights, seed 42, fliplr=0, best.pt kept.
- Runs use unique names with a timestamp (`<model>_v1_YYYYMMDD_HHMMSS`) and `exist_ok=False`; save cells read `results.save_dir`, so previous runs are never overwritten.
- Tests: `tests/test_colab_helpers.py` added (kagglehub success path, classifier class-order assertion, YAML packing names, notebook 03 one-class text); `tests/test_audit_and_split.py` extended for one-class char detector labels and YAMLs.

## Commands run and results (local, Gate B)
- `.venv/Scripts/python.exe -m pytest tests -q` → `8 passed`.
- `.venv/Scripts/python.exe -m ruff check scripts tests` → `All checks passed!`.
- Notebook JSON validated: 01 = 9 cells, 02 = 7, 03 = 7, 04 = 8 (all parse OK).

## Decisions and assumptions
- Reference dataset layout was taken from the public EALPR repository tree (GitHub `ahmedramadan96/EALPR`). Real counts must come from notebook 01 output on the Kaggle copy; no final counts are claimed yet.
- Local reference counts (GitHub tree, not a project run): 2087 vehicle images, 2088 vehicle label files including `classes.txt`, 2069 plate crops, 10505 character crops, 1984 character label files including `classes.txt`, 27 classes. Character class `٠` appears once.
- Notebooks clone the repo from GitHub, so Gate B work is committed and pushed before Colab runs.

## Gate C — in progress (approved 2026-12-28)
- Notebook 02 (plate detector) ran in Colab on T4. Actual metrics: Precision 0.9924, Recall 0.9907, mAP50 0.9895, mAP50-95 0.8986 (from `models/ealpr_plate_detector_v1_metrics.json`, run `plate_detector_v1_20261228_154141`). `models/ealpr_plate_detector_v1.pt` downloaded (6,493,418 bytes).
- Bug found in the metrics export: `epochs_ran` used `len(results.curves)`, which counts metric keys (4), not epochs. Fixed in notebooks 02, 03, 04 with `colab_helpers.count_epochs(RUN / "results.csv")` (rows minus header). The local `ealpr_plate_detector_v1_metrics.json` still has `epochs_ran: 4` until the real epoch count from the run's `results.csv` is confirmed. No retraining, split and audit report unchanged.
- Notebook 03 (character detector) ran in Colab on T4. Actual metrics: Precision 0.9742, Recall 0.9792, mAP50 0.9772, mAP50-95 0.7035, `epochs_ran: 40` (from `models/ealpr_char_detector_v1_metrics.json`, run `char_detector_v1_20261228_162432`). `models/ealpr_char_detector_v1.pt` downloaded.
- User runs notebooks 02, 03, 04 in Colab with T4 GPU in this order: `02_train_plate_detector.ipynb`, `03_train_char_detector.ipynb`, `04_train_char_classifier.ipynb`.
- Required artifacts in local `models/`: `ealpr_plate_detector_v1.pt`, `ealpr_char_detector_v1.pt`, `ealpr_char_classifier_v1.pt`, `ealpr_char_classes.json`, and the three `*_metrics.json` files.
- Do not regenerate the split; `plate_splits.csv` and audit report stay exactly as pushed.

## Gate D — built in parallel with Notebook 04 (2026-12-28)
- Scope requested by user: full recognition pipeline with a clear classifier interface, SQLite storage, Streamlit (Read Plate, History, Dashboard & How It Works), separate Telegram bot on the same recognition service (`/start`, photo, `/last`, `/stats`), optional Groq AI Review button on the plate crop, tests with fake models (no Telegram or Groq calls), pytest + ruff, commit + push.
- Files: `app.py`, `.streamlit/config.toml`, `requirements.txt`, `src/ealpr/config.py`, `src/ealpr/utils/image_validation.py`, `src/ealpr/vision/{detections,detectors,character_classifier,model_loader,pipeline}.py`, `src/ealpr/data/{database,repository}.py`, `src/ealpr/services/{recognition_service,record_service,analytics_service,ai_review_service}.py`, `src/ealpr/integrations/telegram_bot.py`, `src/ealpr/ui/{common,read_plate,history,dashboard}.py`, `scripts/run_telegram_bot.py`, tests `tests/conftest.py` and `tests/test_{image_validation,pipeline,database,recognition_service,ai_review,telegram_bot}.py`.
- Pipeline: plate detector -> highest-confidence plate (warning `multiple_plates_detected` when several) -> 5% plate crop -> character detector -> dedup (IoU >= 0.5) -> 5% char crops -> classifier -> order (`left_to_right` default) -> join. `overall_confidence` stays `None`. Statuses: `success`, `low_confidence` (no characters or a character confidence below 0.5), `no_plate`, `error`.
- Classifier interface: `CharacterClassifier` protocol (`classify(crop) -> (character, confidence)`). `YoloCharacterClassifier` checks `model.names` (after stripping `NN_` prefix) equals `ealpr_char_classes.json` before use. While `ealpr_char_classifier_v1.pt` or `ealpr_char_classes.json` is missing, the app shows the missing files and records `error` with a clear `ModelBundleError` message.
- Thresholds/order fixed in `config.py` (tune on validation only; not yet validated on real images): plate conf 0.25, char detection conf 0.25, char classifier conf 0.50, crop margin 5%, dedup IoU 0.5, char order `left_to_right` (must be checked on labelled Egyptian plates).
- SQLite: `database/ealpr.db`, WAL mode, table `recognition_records` with `record_id, image_path, image_hash, original_filename, annotated_image_path, plate_crop_path, plate_number, plate_bbox, characters_json, warnings_json, overall_confidence, status, error_message, source, created_at, model_version, processing_ms, correct_plate, ai_status, ai_explanation, ai_model`. Every attempt is inserted (invalid upload, pipeline failure, no plate, low confidence, success).
- Images saved in `data/app_images/<record_id>_{original,annotated,plate}.jpg` (not committed).
- Groq AI Review: only the plate crop is resized to max 1280 px wide JPEG and sent; record is saved first and updated in place via `update_ai_review`; plate text/status never change. `GROQ_TIMEOUT_SECONDS=90`, `GROQ_MAX_RETRIES=2`, `temperature=0.2`, `max_completion_tokens=256`, `reasoning_effort=none`; retries only timeout/network/5xx (short backoff); 429 uses Retry-After only if <= 60 s else `ai_status=rate_limited`; auth/model/validation errors are not retried; `ai_status` is `completed|failed|rate_limited|not_configured|not_available`, not a record status.
- Telegram bot: pure `urllib` long polling, token from `TELEGRAM_BOT_TOKEN`, chat allowlist from `TELEGRAM_ALLOWED_CHAT_IDS`; calls `RecognitionService.recognize_bytes(..., source="telegram")`; replies with the annotated image when available; runs separately with `python scripts/run_telegram_bot.py`.
- Streamlit: `streamlit run app.py` (3 pages, sidebar integration status). Upload max 10 MB; processing runs only on the `Read Plate` button click and the result is kept in session state, so reruns do not save duplicate records. Dashboard reads real counts from SQLite and real metrics JSON files if present.
- Local checks run: `pytest tests -q` -> `70 passed`; `ruff check src tests app.py scripts` -> `All checks passed!`; Streamlit page smoke test via `streamlit.testing.v1.AppTest` for all 3 pages plus `app.py` (no exceptions; Read Plate shows missing classifier weights warning); `streamlit run app.py` health endpoint returned `ok` and the preview rendered `Read Plate`.
- Not yet checked: real YOLO inference (torch/ultralytics not installed locally yet), real classifier weights, real Telegram call, real Groq call.

## Commands run and results (local, Gate D)
- `.venv/Scripts/python.exe -m pytest tests -q` -> `70 passed`.
- `.venv/Scripts/python.exe -m ruff check src tests app.py scripts` -> `All checks passed!`.
- `streamlit` 1.69.0 installed in `.venv`; `.venv/Scripts/python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501` -> `/_stcore/health` returned `ok`.

## Gate C/D real verification (2026-12-28)
- Artifacts present: `ealpr_plate_detector_v1.pt`, `ealpr_char_detector_v1.pt`, `ealpr_char_classifier_v1.pt`, `ealpr_char_classes.json`, three metrics JSON files. torch 2.16.0 + ultralytics 8.4.264 installed in `.venv`.
- `model.names` order (prefix stripped) matches `ealpr_char_classes.json` (27 classes): PASS.
- Real validation evaluation script: `scripts/evaluate_validation.py`. Dataset downloaded from Kaggle `mahmoudgafar22/ealpr-master` with kagglehub (cache outside repo). Split unchanged.
- Evaluated 380 / 417 val plates (excluded: 15 multi-box vehicle labels, 21 without char labels, 1 unreadable image `2018`).
- Pipeline exact-match: 345/380 = 90.79%; success 373, low_confidence 7, no_plate 0. Plate detection recall 100% at conf 0.25. Low-confidence flag (cls < 0.50) flagged 7 plates, all wrong, 0 correct.
- Errors (35): extra_char 17 (13 with unmatched extra detection on GT crop; some are incomplete dataset labels e.g. 1494, 1264, 1265), wrong_classification 7, missed_char 3, mixed 8. 10/35 involve ١ misread as أ.
- Character detector on GT plate crops: box recall 99.57% at IoU>=0.5 (2107/2116), 0 duplicate detections after dedup, 35 unmatched predicted boxes (false positives), median per-plate IoU 0.8736, 0 plates median IoU <0.5. Recall by conf: 0.10 0.9944, 0.25 0.9937, 0.40 0.9920.
- Classifier on GT char crops (5% margin): 2090/2116 = 98.77%; errors mostly ١ (12) mostly misread as أ.
- Conclusion on mAP50-95 0.7035: NOT the main cause of errors (box recall 99.57%, median IoU 0.87, missed_char 3/380, no_plate 0). Main causes: extra detections and ١->أ classification confusion. No retraining done.
- Reading order verified on labelled plate `0001`: letters right-to-left + digits left-to-right = `سطن٧١٢٦`. Pipeline default changed to `char_order="egyptian"` with unit tests; `left_to_right`/`right_to_left` still selectable.
- Streamlit real-upload test in browser with default DB: uploaded `0001.jpg` -> `success`, `سطن٧١٢٦`, record `66b58c58ad234077a7df8d426e58eda4` in `database/ealpr.db`, images in `data/app_images/`; History shows the record, Dashboard shows total 1 / success 1 / 100%.
- Report: `reports/validation_eval/validation_summary.md` and `validation_eval.json`; sample images in `reports/validation_eval/samples/`.
- Local checks: `pytest tests -q` -> 71 passed; `ruff check src tests app.py scripts` -> clean.
- Still open: plate detector metrics JSON `epochs_ran` is still the wrong value 4 (needs real count from the Colab `results.csv`); real Telegram and Groq calls not yet tested (need `.env` secrets); final public Streamlit deploy.

## Blockers and next permitted task
- Gate E (real Telegram + Groq) waits for explicit `APPROVED` and local `.env` secrets set by the user.
- Plate detector `epochs_ran` fix waits for the real epoch count from the Colab run.
- Final public Streamlit deployment is the last step before submission (2026-12-29).
