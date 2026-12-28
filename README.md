# EALPR — Egyptian Automatic License Plate Recognition

EALPR is a prototype that reads an Egyptian license plate from one vehicle image.
A user uploads a photo, and the system returns:

- the plate text (Arabic letters and Arabic-Indic digits),
- an annotated image with the plate and character boxes,
- a saved history record with the date, time, status, and processing time.

A Streamlit web app and a private Telegram bot share the same recognition service,
and every attempt is stored in a local SQLite database.

**Developed as part of the NTI scholarship — AI for Business track.**

---

## AI for Business Context

### Business problem

Many teams still write plate numbers by hand. This happens in parking garages,
residential compounds, fleet and logistics companies, warehouses, and vehicle yards.
Manual entry takes time, causes typing mistakes, and makes searching, follow-up,
and analysis hard because the records live in notebooks or scattered files.

### Proposed solution

Turn one vehicle photo into a clean digital record. Each record contains the plate
number, the plate image, the reading date, and the result status. Staff can review
the record later, filter it, and see simple statistics.

### Target business users

- Parking operators
- Residential compounds and facility security teams
- Fleet and logistics companies
- Warehouses and vehicle yards

### Business value

- Less time spent on manual vehicle registration.
- Fewer plate number typing errors.
- A searchable record instead of paper notebooks or scattered files.
- A dashboard to follow total readings and success or failure statuses.
- A Telegram bot so staff at the gate can work from a phone.
- An optional AI Review second opinion for uncertain cases.

The value above is the expected business value of the prototype. It is not a
measured saving in money or time. The system is not in use by any company today.
No ROI, customer count, or saving figure is claimed.

### Business KPIs to measure

- Exact-match plate accuracy (full plate read correctly)
- Average processing time per vehicle
- Percentage of records needing manual correction
- Number of successful, low-confidence, and failed readings
- Number of vehicles processed per day

### Responsible business use

Plate data is sensitive. Access to the database and the bot must be restricted to
authorized staff. Set a clear policy for how long images and records are kept.
Use a person to review low-confidence results before any action is taken.

### Future business expansion (ideas only, not built)

These are future ideas. They are not current features.

- Camera or gate integration
- Parking payment integration
- Fleet, ERP, or CRM integration
- Alerts for authorized or blocked vehicles
- Analytics reports by time, location, and vehicle frequency

---

## Key features

- Three-model YOLO pipeline: plate detector, character detector, character classifier.
- Streamlit app with three pages: **Read Plate**, **History**, **Dashboard & How It Works**.
- Private Telegram bot with an allowed chat ID list.
- Optional Groq AI Review on the plate crop only.
- Local SQLite history.
- Saved original image, annotated image, and plate crop for each record.
- Clear result statuses (`success`, `low_confidence`, `no_plate`, `error`) and warnings.

---

## Architecture in detail

### Training time vs runtime

Training and inference run in two different places:

- **Training time (Google Colab):** Four notebooks audit the dataset, lock the split,
  train the three YOLO models, and export weights and metrics. Training uses the
  EALPR dataset and a GPU.
- **Runtime (local PC, or later Streamlit Cloud):** The app loads the exported weights
  from `models/`, runs inference on new images, and saves results. No training happens
  at runtime.

### Main components

| Component | Responsibility | Business value |
|---|---|---|
| YOLO pipeline (`src/ealpr/vision/`) | Detect the plate, detect characters, classify each character, order the text | Automates reading the plate number |
| Recognition Service (`src/ealpr/services/recognition_service.py`) | Validate the image, run the pipeline, save images, save one record | One shared logic for Streamlit and Telegram |
| SQLite repository (`src/ealpr/data/`) | Store and query recognition records | Audit history and data for analysis |
| Streamlit UI (`src/ealpr/ui/`) | Read Plate, History, and Dashboard pages | Daily use, review, and management overview |
| Telegram bot (`src/ealpr/integrations/telegram_bot.py`) | Private mobile input at the gate | Fast entry for field staff |
| Groq AI Review (`src/ealpr/services/ai_review_service.py`) | Optional second opinion on the plate crop | Helpful check for uncertain cases |
| Config (`src/ealpr/config.py`) | Model files, thresholds, upload limits, env values | One place for fixed rules |

### The pipeline step by step

```
Vehicle image
  -> Plate Detector            (finds plate boxes, keeps the best one)
  -> plate crop with 5% margin
  -> Character Detector        (finds character boxes)
  -> remove duplicate boxes    (IoU >= 0.5)
  -> character crops with 5% margin
  -> Character Classifier      (27 classes: 17 letters + 10 digits)
  -> reading order             (letters right-to-left, then digits left-to-right)
  -> final plate text
```

1. **Image validation:** accept JPG, JPEG, PNG, or WebP up to 10 MB, check the file is
   readable, and apply EXIF orientation.
2. **Plate detection:** the plate detector (one class `license_plate`) finds plates.
   The highest-confidence plate is used. If several plates are found, the result gets
   the warning `multiple_plates_detected`.
3. **Plate crop:** the plate box grows by a 5% margin, so edge characters are not cut.
4. **Character detection:** the character detector finds character boxes on the crop.
5. **Deduplication:** boxes that overlap with IoU >= 0.5 are removed and the result gets
   the warning `duplicate_character_detections_removed`.
6. **Classification:** each character crop goes to the character classifier (27 classes).
7. **Text order:** letters are read right-to-left (right block), then digits are read
   left-to-right (left block). Example: plate `0001` reads `سطن٧١٢٦`.

### Why one class `char` in the detector, and 27 classes in the classifier

The character detector only answers "where is a character?" So it needs one class
named `char`. It does not need to know which character it is. The classifier then
answers "which character is this?" with 27 classes: 17 Arabic letters and 10
Arabic-Indic digits. Keeping the two jobs separate makes each model simpler to
train and lets the classifier focus on character identity. The classifier class
order is checked against `models/ealpr_char_classes.json` before use.

### Shared Recognition Service

Streamlit and Telegram do not duplicate logic. Both call the same
`RecognitionService`. The service validates the image, runs the pipeline, saves the
original, annotated, and plate-crop images, and inserts one record in SQLite.
Only the `source` field differs: `streamlit` or `telegram`.

### SQLite and WAL

Records are stored in `database/ealpr.db` in WAL mode. WAL allows the Streamlit app
and the Telegram bot to read and write the same database from two separate processes
without blocking each other. Each recognition record stores:

- `record_id`, `created_at` (UTC), `source`, `model_version`
- original filename and image hash
- paths for the original image, annotated image, and plate crop
- `plate_number`, `plate_bbox`, per-character results, warnings
- `status`, `error_message`, `processing_ms`
- `overall_confidence` (kept `None` on purpose, see limitations)
- AI Review fields: `ai_status`, `ai_explanation`, `ai_model`

Every attempt is saved, including invalid uploads, `no_plate`, `low_confidence`,
and errors. This gives an audit trail instead of silent failures.

### Groq AI Review

Groq (`qwen/qwen3.8-27b`) is optional and runs only when the user clicks
**AI Review with Groq**. It receives only the plate crop (resized to at most 1280 px
wide JPEG). The record is saved first, then the AI fields are updated in place.
AI Review never changes the YOLO plate text or the record status. Its status is one
of `completed`, `failed`, `rate_limited`, `not_configured`, or `not_available`.
Timeout is 90 s, with up to 2 retries for network errors and server errors.

### Result statuses and warnings

| Status | Meaning |
|---|---|
| `success` | Plate text was read and every character confidence is >= 0.50 |
| `low_confidence` | No characters were found, or at least one character confidence is < 0.50 |
| `no_plate` | No plate was found in the image |
| `error` | Invalid upload, missing model file, or processing failure |

Warnings include `no_plate_detected`, `multiple_plates_detected`,
`duplicate_character_detections_removed`, `no_characters_detected`,
`low_character_confidence`, and `unexpected_character_count`.

### Design decisions

- **Separate detector and classifier:** simpler training and clearer errors.
- **5% crop margin:** keeps edge characters inside the crop.
- **Best plate only:** one clear result per image instead of mixing plates.
- **Egyptian reading order:** verified on a labelled plate (`0001` -> `سطن٧١٢٦`).
- **Status separation:** uncertain readings are marked, not saved as silent successes.
- **`overall_confidence` stays `None`:** there is no calibrated formula for one
  combined confidence yet, so the app shows per-character confidence only.
- **Model files stay out of Git:** weights are large and are downloaded from Colab.

### Current limits

- Thresholds were reviewed on the validation split only.
- `١` is sometimes misread as `أ` (see Verified Results).
- Extra character boxes can appear on some plates.
- The validation data comes from the same dataset as training, so real street or
  phone photos may be harder.
- No public deployment has been tested yet.

### Business value of each technical part

- **YOLO pipeline:** automates plate reading instead of manual typing.
- **Streamlit Dashboard:** follow-up, management view, and simple reports.
- **Telegram Bot:** fast entry for staff in the field.
- **SQLite History:** audit record and data for later analysis.
- **Groq AI Review:** optional second opinion for hard cases.
- **Status handling:** keeps uncertain results visible instead of saving wrong text
  as a silent success.

### Architecture diagram

```mermaid
flowchart TB
    subgraph TRAIN["Training time - Google Colab"]
        DS["EALPR dataset"] --> NB["Notebooks 01-04"]
        NB --> W["models/ weights + class map + metrics"]
    end

    subgraph RUNTIME["Runtime - local PC or Streamlit Cloud"]
        UI["Streamlit app - 3 pages"] --> RS["Recognition Service"]
        TG["Telegram bot - private"] --> RS
        RS --> VAL["Image validation"]
        VAL --> PIPE["YOLO pipeline"]
        PIPE --> PD["Plate Detector"]
        PD --> PC["Plate crop 5 percent margin"]
        PC --> CD["Character Detector"]
        CD --> DEDUP["Deduplicate boxes"]
        DEDUP --> CC["Character Classifier - 27 classes"]
        CC --> TXT["Letters right-to-left, then digits left-to-right"]
        RS --> DB["SQLite database - WAL"]
        RS --> IMG["Saved images - original, annotated, plate crop"]
        UI --> AIR["Groq AI Review - optional, plate crop only"]
        AIR --> DB
    end

    W --> PD
    W --> CD
    W --> CC
    DB --> UI
```

### Sequence diagram — one image from upload to saved result

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit or Telegram
    participant Service as Recognition Service
    participant Pipeline as YOLO Pipeline
    participant DB as SQLite
    User->>UI: Send vehicle image
    UI->>Service: recognize_bytes(data, filename, source)
    Service->>Service: Validate image and save original
    Service->>Pipeline: run(image)
    Pipeline->>Pipeline: Plate detect, char detect, classify, order text
    Pipeline-->>Service: status, plate text, characters, images
    Service->>Service: Save annotated image and plate crop
    Service->>DB: Insert recognition record
    Service-->>UI: Response with plate text, status, images
    UI-->>User: Show plate text, annotated image, plate crop, warnings
```

---

## Dataset and training

Only the public **EALPR** dataset (Kaggle `mahmoudgafar22/ealpr-master`) was used
for training and validation. From the committed audit report
(`reports/stage1_audit/audit_report.md`):

- 2,087 vehicle images
- 2,069 plate crops
- 10,505 character crops
- 27 classes (17 Arabic letters + 10 Arabic-Indic digits)

The split is fixed with seed 42, grouped by source plate, with near-duplicate
images kept in the same group:

- 1,670 training plates
- 417 validation plates
- No overlap between train and validation plate IDs
- The rare class `٠` has only 1 crop, so its plate is forced into training

Training runs in Google Colab on a T4 GPU with pretrained YOLOv8n models, a fixed
seed, early stopping, `fliplr=0.0`, and `best.pt` kept:

| Notebook | Model | Max epochs | Patience | Notes |
|---|---|---|---|---|
| `02_train_plate_detector.ipynb` | YOLOv8n detector | 50 | 12 | 1 class `license_plate` |
| `03_train_char_detector.ipynb` | YOLOv8n detector | 40 | 10 | 1 class `char` |
| `04_train_char_classifier.ipynb` | YOLOv8n-cls classifier | 30 | 8 | 27 classes, `imgsz=160` |

After training, the weights, the class mapping, and the metrics files are downloaded
into `models/`. External images (real street or phone photos) are for testing only and
are never used for training or tuning.

---

## Models and Verified Results

All values below are copied from `models/*_metrics.json` and
`reports/validation_eval/validation_eval.json`.

### Validation metrics per model

| Model | Precision | Recall | mAP50 | mAP50-95 | Top-1 | Top-5 | Epochs |
|---|---|---|---|---|---|---|---|
| Plate detector | 0.9924 | 0.9907 | 0.9895 | 0.8986 | — | — | pending verification |
| Character detector | 0.9742 | 0.9792 | 0.9772 | 0.7035 | — | — | 40 |
| Character classifier | — | — | — | — | 0.9951 | 0.9989 | 18 |

Notes:

- The plate detector `epochs_ran` value in the metrics file is known to be wrong
  (an export bug). The real count is pending verification from the Colab
  `results.csv`, so it is not shown here as a number.
- The character classifier stopped early at 18 epochs.
- These are validation metrics for each stage. They are not the accuracy of the
  full system.

### End-to-end validation evaluation (real models)

Measured by `scripts/evaluate_validation.py` on the locked validation split:

- Validation plates: 417
- Evaluated with ground-truth text: **380** (15 multi-plate labels and 21 plates
  without character labels were excluded; 1 image file was unreadable)
- **Exact-match:** 345 / 380 = **90.79%**
- Result status on these 380 images: success 373, low_confidence 7, no_plate 0, error 0
- Plate detection recall at the default threshold 0.25: 100% of the 380 images
- Mean processing time: 288 ms per image on CPU after model load
- Character detector on ground-truth plate crops: box recall 99.57% at IoU >= 0.5
  (2,107 of 2,116 boxes), median per-plate box IoU 0.87, 35 extra boxes (false positives)
- Classifier on ground-truth character crops with 5% margin: 2,090 / 2,116 = 98.77%

Error breakdown of the 35 failed plates:

| Error type | Count | Note |
|---|---|---|
| Extra character | 17 | 13 show an extra detection box; some dataset labels are incomplete (for example plate `1494` labels only 3 letters although 4 digits are visible) |
| Wrong classification | 7 | Mostly `١` read as `أ` |
| Missed character | 3 | |
| Mixed | 8 | Mostly `١` read as `أ` plus a shifted or extra character |
| Plate not detected / poor plate box / no characters | 0 | |

10 of the 35 failures involve `١` misread as `أ`. The low-confidence flag (classifier
confidence below 0.50) marked 7 plates, and all 7 were wrong. No correct plate was marked.

### How to Read These Metrics

The metrics above describe different things. Detection metrics measure *where* the
model finds plates or characters. Classification accuracy measures *which* character
a crop is. Exact-match measures whether the *whole plate* is correct. Do not multiply
stage numbers together and call the result the full system accuracy.

1. **Precision** — Of all items the model said it found, how many were real?
   Example: a precision near 0.99 means most detections are correct and false
   detections are rare. This example explains the idea; it is not a literal count
   from our results.

2. **Recall** — Of all real items in the image, how many did the model find?
   Example: a recall near 0.98 means the model finds most real items and misses a
   small share. This example explains the idea; it is not a literal count from our
   results.

3. **IoU (Intersection over Union)** — A simple overlap score between the box the
   model drew and the true box around a plate or a character. The more the two boxes
   overlap, the more accurate the box position is.

4. **mAP50** — A detection counts as correct when the predicted box overlaps the true
   box by at least 50% (IoU >= 0.5). This is the easiest and most common check that
   the model finds the item in roughly the right place. Our results: Plate Detector
   mAP50 = 0.9895, Character Detector mAP50 = 0.9772.

5. **mAP50-95** — The average score across harder overlap levels, from 50% up to 95%.
   It also measures how tight and exact the box is, not only that the item was found.
   It is lower than mAP50 because exact box edges are harder to match, especially for
   small characters where a few pixels change the overlap a lot. Our results: Plate
   Detector mAP50-95 = 0.8986, Character Detector mAP50-95 = 0.7035. This is **not**
   accuracy, and it does **not** mean the model reads only about 70% of characters.
   In our real evaluation, the character detector still found 99.57% of character
   boxes at IoU >= 0.5, and the full plate exact-match was 90.79%.

6. **Top-1 Accuracy** — The classifier's first choice is the correct character.
   Our result is 0.9951 on validation character crops. The app uses the Top-1
   prediction as the actual result.

7. **Top-5 Accuracy** — The correct answer is among the classifier's first five
   choices. Our result is 0.9989. Top-5 is a useful diagnostic to see how close the
   model is, but the app does not use it as a result.

8. **Epoch** — One full pass over the training data. Training uses early stopping and
   keeps the best checkpoint by validation score, not always the last epoch. Our
   Character Detector trained 40 epochs, and the Character Classifier stopped at 18.

9. **Validation** — Data that was not used for training. It measures performance and
   selects the best model version. Our validation comes from the same dataset, so
   performance on real phone or street photos may differ because of light, angle,
   image quality, and distance.

10. **Confidence** — The model's own score for a prediction. It is not a guarantee that
    the result is correct. This is why the system has `success`, `low_confidence`, and
    `error` statuses, plus human review or optional AI Review for uncertain cases.

11. **Exact-Match Accuracy** — The most important final measure for the whole system.
    The full plate must be correct: every letter, every digit, and the order, with no
    mistake at all. It is harder than the accuracy of one stage, because one wrong
    character makes the whole plate a mismatch. Our measured value is 345 / 380 =
    90.79% on 380 validation plates with ground-truth text. This sample excludes
    15 multi-plate labels, 21 plates without character labels, and 1 unreadable image.

### Notes on the results

- The table shows validation metrics for each stage. The final judgment is the
  end-to-end Exact-Match of the full plate.
- Real-world photos may perform differently from validation images.
- Class `٠` has only 1 crop in the whole dataset. The system has almost no training
  examples for it, so readings that contain `٠` are not reliable. This is a known
  limit and is documented here on purpose.
- The character classifier result on ground-truth crops was 98.77% in our evaluation
  run, slightly below the 0.9951 training validation metric, because crops come with
  the 5% margin and come from real images, not the training folder crops.

---

## Project structure

```
ealpr-project/
├── app.py                          # Streamlit entry point (3 pages)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .streamlit/config.toml          # Upload size limit (10 MB)
├── models/
│   ├── README.md                   # Model bundle notes
│   ├── ealpr_char_classes.json     # 27 class names in classifier order
│   ├── ealpr_*_v1_metrics.json     # Training metrics from Colab
│   └── ealpr_*.pt                  # Model weights (not committed to Git)
├── src/ealpr/
│   ├── config.py                   # Settings, thresholds, env loading
│   ├── vision/                     # Detectors, classifier adapter, pipeline
│   ├── data/                       # SQLite schema and repository
│   ├── services/                   # Recognition, records, analytics, AI Review
│   ├── integrations/telegram_bot.py# Private Telegram bot
│   ├── ui/                         # Streamlit pages and shared helpers
│   └── utils/image_validation.py   # File type, size, readability checks
├── scripts/
│   ├── audit_and_split.py          # Dataset audit and locked split
│   ├── colab_helpers.py            # Shared Colab helpers
│   ├── evaluate_validation.py      # Real validation evaluation
│   └── run_telegram_bot.py         # Start the Telegram bot
├── notebooks/                      # 01 audit/split, 02-04 training in Colab
├── tests/                          # Fake-model tests (no network calls)
├── reports/
│   ├── stage1_audit/               # Locked audit report and split CSV
│   └── validation_eval/            # Real evaluation results and sample images
├── data/app_images/                # Saved images per record (ignored by Git)
└── database/ealpr.db               # Local SQLite database (ignored by Git)
```

---

## Setup and local run

Requirements: Windows, Python 3.11, and the project repository.

```bash
# 1) Create and activate the virtual environment (Git Bash on Windows)
python -m venv .venv
source .venv/Scripts/activate

# 2) Install dependencies (ultralytics installs torch)
python -m pip install -r requirements.txt
```

If you do not activate the environment, use `.venv/Scripts/python.exe` instead of
`python` in the commands below.

Put these four files in `models/` (downloaded from the Colab training runs):

- `ealpr_plate_detector_v1.pt`
- `ealpr_char_detector_v1.pt`
- `ealpr_char_classifier_v1.pt`
- `ealpr_char_classes.json`

The `.pt` weights are not in Git. The app shows a clear message if a file is missing.
The three `ealpr_*_v1_metrics.json` files are already in `models/`.

```bash
# 3) Run the Streamlit app (Read Plate, History, Dashboard & How It Works)
.venv/Scripts/python.exe -m streamlit run app.py

# 4) Run the Telegram bot (separate process, needs .env values)
.venv/Scripts/python.exe scripts/run_telegram_bot.py

# 5) Run tests and lint (tests use fake models and make no network calls)
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m ruff check src tests app.py scripts

# Optional: repeat the real validation evaluation
# Needs the EALPR dataset folder and real weights in models/
.venv/Scripts/python.exe scripts/evaluate_validation.py --dataset-root <path-to-EALPR-master>
```

---

## Environment variables

Copy `.env.example` to `.env` and fill the values locally. `.env` is ignored by Git.
Never commit secrets.

| Variable | Meaning |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Bot token from @BotFather. Needed to start the bot. |
| `TELEGRAM_ALLOWED_CHAT_IDS` | Numeric chat IDs allowed to use the bot, separated by commas. |
| `GROQ_API_KEY` | Groq API key for AI Review. Optional. |
| `GROQ_MODEL` | Groq model name. Default: `qwen/qwen3.8-27b`. |
| `GROQ_TIMEOUT_SECONDS` | Groq request timeout in seconds. Default: 90. |
| `GROQ_MAX_RETRIES` | Number of retries for network or server errors. Default: 2. |

The Telegram bot is private. It rejects any chat that is not in
`TELEGRAM_ALLOWED_CHAT_IDS`. To find your chat ID: send a message to your bot, then
open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and read
`message.chat.id`. Groq is optional. Without `GROQ_API_KEY`, the AI Review button
explains that it is not configured and YOLO reading still works.

Other fixed rules (thresholds, upload limit, database path) live in
`src/ealpr/config.py`.

---

## How to use

### Streamlit

1. Open the app and go to **Read Plate**.
2. Upload one vehicle image (JPG, JPEG, PNG, or WebP, max 10 MB).
3. Click **Read Plate**. The app shows the status, the plate text, the annotated
   image (plate box in green), the plate crop, per-character results with confidence,
   and any warnings. The record is saved to History.
4. Click **AI Review with Groq** if configured, to get a second opinion on the plate
   crop. The YOLO result does not change.
5. Open **History** to filter records by status or source, inspect one record, and
   download a CSV.
6. Open **Dashboard & How It Works** to see totals, success rate, counts by status
   and source, the recorded model metrics, and the system explanation.

### Telegram

1. Start the bot with `scripts/run_telegram_bot.py` after setting `.env`.
2. Send `/start` to see the commands.
3. Send a vehicle photo. The bot runs the same Recognition Service and replies with
   the plate result and the annotated image when available.
4. `/last` shows the latest saved record. `/stats` shows simple counts from saved records.

Real live Telegram and Groq calls have not been tested yet. Both are covered by
fake-model tests only. The Streamlit app flow was tested with a real image and real
models (see Testing and verification).

---

## Deployment

The public Streamlit link is not available yet, and deployment is not done.

Plan for Streamlit Community Cloud:

1. Push the project to GitHub (already done for code, docs, and metrics files).
2. Point Streamlit Community Cloud to the repository and `app.py`.
3. Make the four model files available to the app. They are not in Git (`.pt` files
   are ignored), so the deploy environment needs them through a chosen method, such
   as a private asset location or a managed download at startup. This step is not
   built yet.
4. Add `GROQ_API_KEY` and any other needed values in Streamlit secrets or the host
   environment settings. Never put secrets in Git.
5. Test the public link with real images before sharing it.

Important limit: on Streamlit Cloud the file system can be reset, so SQLite records
and saved images there may be temporary. The local database and images are the main
record store now. A hosted database is needed if records must survive restarts.

---

## Testing and verification

### Automated tests and lint

- Fake-model tests: 71 tests pass with `pytest tests -q`. They use fake detectors,
  a fake classifier, and fake Telegram and Groq behavior. They make no network calls.
- Lint: `ruff check src tests app.py scripts` passes.
- The tests cover image validation, the pipeline and ordering, the database,
  the recognition service, AI Review error handling, the Telegram bot, and the
  dataset audit/split helpers.

### Real inference checks (done)

- Model files loaded from `models/`, and the classifier class order matched
  `ealpr_char_classes.json` (27 classes).
- Real evaluation on the locked validation split: 345 / 380 = 90.79% exact-match,
  with the error breakdown shown above. The split and audit report were not changed,
  and no model was retrained.
- Reading order checked on labelled plate `0001`: letters right-to-left + digits
  left-to-right gives `سطن٧١٢٦`.
- Thresholds reviewed on validation data: plate conf 0.25, character detector conf
  0.25, classifier conf 0.50.
- Character detector concern (mAP50-95 = 0.7035): box recall was 99.57% at IoU >= 0.5
  and only 3 plates had a missed character, so low mAP50-95 was not the main error
  cause. Main causes were extra detections and `١` read as `أ`.

### Streamlit real-upload check (done)

- Uploaded a real vehicle image in the browser to the running app.
- Result: status `success`, plate `سطن٧١٢٦`, annotated image and plate crop shown.
- The SQLite record was saved (source `streamlit`), History showed it, and Dashboard
  showed Total 1, Today 1, Successful reads 1, and Success rate 100.0%.

### Still pending

- Real live Telegram bot conversation and real live Groq AI Review call.
- Plate detector real `epochs_ran` value from the Colab `results.csv`.
- Public Streamlit deployment and test with real images.

---

## Limitations and future work

Current limits:

- The validation split comes from the same dataset as training. Real street or phone
  photos can be harder (light, blur, angle, distance, plate condition).
- `١` is sometimes read as `أ`, and some plates get an extra character box.
- Class `٠` has only 1 crop in the dataset, so readings with `٠` are unreliable.
- `overall_confidence` is `None`: there is no calibrated single confidence score yet.
- AI Review and Telegram bot are built and unit-tested, but real live calls are still
  pending.
- The app is not publicly deployed yet.
- SQLite and saved images are local; on a cloud host the file system can reset.

Future work:

- Collect a separate external test set of real photos with manually verified plate
  text, and measure exact-match on it.
- Improve `١` versus `أ` separation with more labelled examples.
- Reduce extra character detections with better deduplication or a confidence check.
- Add more examples for rare classes such as `٠`.
- Add a hosted database for the public deployment.
- Run live Telegram and Groq verification and record the results.
- Later business integrations (camera or gate, payments, fleet systems, alerts,
  analytics reports) only after the core system is verified on real images.
