# EALPR — System Architecture

## 1. Architecture Principles

1. **One recognition core:** Streamlit and Telegram must call the same application service and inference pipeline.
2. **Separation of concerns:** UI, integrations, business logic, model inference, and persistence must remain separate.
3. **AI API is not the primary OCR engine:** the three computer-vision models perform plate recognition. Groq only explains database-backed analytics and, on explicit request, reviews the plate crop as a separate second opinion.
4. **Persist every attempt:** successful reads, no-plate results, and processing failures must be traceable.
5. **No fabricated results:** metrics are calculated from stored records and verified ground truth.
6. **Colab trains, VS Code runs:** train YOLO models in Google Colab, download the final artifacts to the local device, then develop/test/run in VS Code using local files and SQLite.

## 2. High-Level Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Multi-page App]
    U --> TG[Telegram Bot]

    UI --> S[Application Service]
    TG --> S

    S --> V[Image Validation]
    V --> P[Shared Recognition Pipeline]

    subgraph CV[Computer Vision Core]
        P --> PD[Plate Detection - YOLO]
        PD --> CD[Character Detection - YOLO]
        CD --> CC[Character Classification - YOLO Classification]
        CC --> R[Character Ordering and Text Reconstruction]
    end

    R --> DB[(SQLite Database)]
    V --> DB
    S --> FS[(Image Storage)]
    R --> UI
    R --> TG

    UI --> AI[AI Assistant Service]
    AI --> Q[Approved Analytics / Query Layer]
    Q --> DB
    Q --> LLM[External AI API]
    LLM --> AI
    AI --> UI
```

## 3. Main Layers

### 3.1 Presentation Layer

**Streamlit**
- Dashboard with analytics summary.
- Recognition page.
- Recognition history with record details.
- AI Assistant.
- Integration status shown in the sidebar; no separate Settings page in the MVP.

**Telegram Bot**
- Receives one image per request.
- Supports a small command set such as `/start`, `/last`, `/today`, and `/stats`.
- Sends image requests to the shared application service.
- Does not contain a second copy of the recognition logic.

### 3.2 Application Layer

Suggested modules:

- `recognition_service.py`: validates the request, calls inference, persists the result, and returns a structured response.
- `image_validation.py`: checks file type, size, and readability.
- `record_service.py`: retrieves records and handles record-level operations.
- `analytics_service.py`: computes approved aggregate metrics.
- `ai_assistant_service.py`: coordinates safe natural-language analytics.

This layer coordinates operations. It should not contain model-training code or Streamlit-specific UI code.

### 3.3 Computer Vision Layer

The inference sequence is:

1. **Plate Detection:** detect the license-plate bounding box in the full vehicle image.
2. **Plate Crop:** crop the selected plate with a controlled margin.
3. **Character Detection:** detect character bounding boxes within the plate crop.
4. **Character Crop:** crop each detected character with a controlled margin.
5. **Character Classification:** classify each crop into one of the supported character classes.
6. **Text Reconstruction:** order the characters and assemble the final plate string.
7. **Result Validation:** check structural expectations and mark uncertain or incomplete outputs appropriately.

The exact supported classes and character order must come from the dataset and verified examples. Do not assume a reading direction without testing it against real labelled Egyptian plates.

The end-to-end inference function orchestrates these models; it is not a fourth model.

### 3.4 Data Layer

**SQLite** is suitable for the first local prototype.

Suggested tables:

#### `recognition_records`

| Column | Purpose |
|---|---|
| `record_id` | Unique record identifier |
| `image_path` | Controlled local path or storage key |
| `image_hash` | Optional hash to identify identical uploaded files |
| `plate_number` | Reconstructed plate text; nullable if unsuccessful |
| `overall_confidence` | Available aggregate confidence; nullable if unavailable |
| `status` | `success`, `no_plate`, `low_confidence`, or `error` |
| `error_message` | Safe diagnostic message, if applicable |
| `source` | `streamlit` or `telegram` |
| `created_at` | Timestamp stored in a consistent timezone |
| `model_version` | Version or identifier of the model bundle |

#### `recognition_characters` (optional for MVP)

| Column | Purpose |
|---|---|
| `character_id` | Unique identifier |
| `record_id` | Foreign key to `recognition_records` |
| `position_index` | Reconstructed character position |
| `predicted_character` | Predicted symbol |
| `class_confidence` | Classifier confidence |
| `bbox` | Character bounding box, stored in a documented format |

Use the character table if per-character error analysis is required. Otherwise, a structured JSON field may be sufficient for the first prototype.

### 3.5 Image Storage

- Store uploaded images in a non-public application data directory.
- Store only the relative path or storage key in SQLite.
- Generate safe unique filenames; do not trust the uploaded filename.
- Restrict supported image formats and maximum upload size.
- Do not commit uploaded images, datasets, model weights, database files, or secrets to Git.
- Define a retention policy before storing real-world images for a long period.

### 3.6 AI API Assistant

The AI Assistant must follow this flow:

`Natural-language question → intent/approved operation → database query → structured result → AI response`

Examples:
- “How many images were processed today?”
- “How many successful reads were recorded this week?”
- “Show the latest five recognition records.”
- “Which character classes have the most recorded classification errors?” (Only if verified labels and character-level evaluation data exist.)

Safety and correctness rules:
- The database/query layer calculates counts, rates, and metrics.
- The AI API receives only the minimum data needed to explain the result.
- Send only the cropped plate image to Groq when the user explicitly requests AI Review; do not send the full car image or full plate numbers in analytics prompts.
- Do not let the model execute arbitrary SQL.
- If a metric cannot be calculated from available data, say that it is unavailable.
- Do not describe a model confidence score as verified accuracy.

### 3.7 Telegram Integration

- Telegram is an alternate input/output channel, not a separate recognition engine.
- Each message may contain one image only for the MVP.
- The bot calls `recognition_service.py`.
- Store `source = telegram` in the record.
- Handle unsupported files, oversized images, Telegram download failures, and recognition errors gracefully.
- Keep the bot token in an environment variable; never hard-code or commit it.

**Runtime note:** a Telegram polling bot is a long-running process. Run it as a separate process from Streamlit during local development. Do not assume Streamlit Community Cloud will keep a background polling process alive.

## 4. Suggested VS Code Project Structure

```text
EALPR/
├── app.py
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Recognition.py
│   ├── 3_History.py
│   └── 4_AI_Assistant.py
├── src/
│   └── ealpr/
│       ├── __init__.py
│       ├── config.py
│       ├── services/
│       │   ├── recognition_service.py
│       │   ├── record_service.py
│       │   ├── analytics_service.py
│       │   └── ai_assistant_service.py
│       ├── vision/
│       │   ├── pipeline.py
│       │   ├── plate_detector.py
│       │   ├── character_detector.py
│       │   ├── character_classifier.py
│       │   └── reconstruction.py
│       ├── data/
│       │   ├── database.py
│       │   ├── models.py
│       │   └── repository.py
│       ├── integrations/
│       │   └── telegram_bot.py
│       └── utils/
│           ├── image_validation.py
│           └── logging_config.py
├── training/
│   ├── notebooks/
│   └── scripts/
├── models/
│   └── README.md
├── data/
│   ├── raw/
│   ├── processed/
│   ├── external_test/
│   └── app_images/
├── database/
├── tests/
├── reports/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The folder names may be adjusted during setup, but the separation between training, inference, UI, integrations, and storage must remain.

## 5. Request and Response Contract

All interfaces should call one service and receive a consistent result object.

Example response shape:

```python
{
    "record_id": "generated-id",
    "status": "success",
    "plate_number": "reconstructed-text",
    "overall_confidence": 0.91,
    "annotated_image_path": "relative/path/to/image",
    "created_at": "ISO-8601 timestamp",
    "source": "streamlit",
    "model_version": "ealpr-v1"
}
```

This is an illustrative contract, not a claim that the model will return the shown confidence or text. Use `None` for unavailable values and define the actual status values centrally.

## 6. Development and Deployment

### Local development in VS Code

- Create and activate a Python virtual environment.
- Install pinned project dependencies.
- Configure secrets through `.env`.
- Train the YOLO models in Google Colab, download the final artifacts to the device, and place them in the local `models/` directory. Verify they load on the local CPU before building UI around them.
- Run Streamlit and Telegram Bot as separate processes.
- Use local SQLite and local image storage for the first working prototype.

### Deployment considerations

- Streamlit hosting and Telegram Bot hosting have different runtime needs.
- Local SQLite files and local image folders may not be persistent on ephemeral hosting.
- Before deployment, choose persistent database and image storage if records must survive restarts.
- Never deploy with debug credentials, exposed image folders, or committed API keys.

## 7. Required Artifact Bundle and Runtime Rules

Colab must hand over exactly this local bundle; the app must fail with a clear setup error if any required file is missing or the class order mismatches:

```text
models/
  ealpr_plate_detector_v1.pt
  ealpr_char_detector_v1.pt
  ealpr_char_classifier_v1.pt
  ealpr_char_classes.json
  metrics.json
  README.md
```

`models/README.md` records training date, dataset version/source, notebook names, split seed, artifact version, and how an evaluator obtains the weights if they are not committed to Git.

Additional record fields required by the contract: `annotated_image_path`, `original_filename`, `plate_bbox`, `characters_json`, `warnings_json`, `correct_plate`, `processing_ms`, `ai_status`, `ai_explanation`, and `ai_model`. For the MVP, characters are stored as JSON in the record; do not build both a JSON field and a character table.

Recognition rules to fix in config before Stage 5 approval: plate/character confidence thresholds, 5% crop margins, duplicate-detection handling, the exact `low_confidence` rule, and highest-confidence-plate selection with a warning when several plates are found. `overall_confidence` must have one documented formula or remain `None`; do not average unlike confidences silently.

Streamlit must cache model loading and prevent duplicate saves on reruns (process only on explicit button action and keep the saved record ID in session state). Apply EXIF orientation correction during image decoding. SQLite runs in WAL mode because Streamlit and Telegram are separate processes.

The AI Assistant model is fixed as `qwen/qwen3.8-27b` (vision-capable). Intent routing is deterministic rules/keywords to an allowlist of operations; Groq phrases the retrieved result for analytics questions. Latest-record analytics answers mask full plate numbers before anything is sent to the API; plate-crop review is a separate explicit action. Invalid or failed AI output falls back to a deterministic template.

Telegram is allow-listed by chat ID during the demo and replies with the annotated image when available.

Groq timeout policy: `GROQ_TIMEOUT_SECONDS=90`, `GROQ_MAX_RETRIES=2`, `reasoning_effort="none"`, `temperature=0.2`, and `max_completion_tokens=256`. Resize/compress the plate crop to at most 1280 px wide JPEG before base64 encoding. Retry only timeout/connection/5xx failures with short backoff; on `429`, respect `Retry-After` only if it is at most 60 seconds, otherwise set `ai_status="rate_limited"` on the existing record; it is not a fifth record status. Never retry auth/model/validation errors. Save the YOLO record before calling Groq, show a spinner in Streamlit and a typing/interim message in Telegram, then update the same record with the Groq result.

Accuracy priority: follow `05_ACCURACY_AND_OVERFITTING.md` for split discipline, early stopping, augmentation limits, metrics, and locked external testing.
