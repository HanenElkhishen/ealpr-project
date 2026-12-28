# EALPR — Project Overview

**Project name:** Egyptian Automatic License Plate Recognition (EALPR)  
**Project type:** Applied Computer Vision, AI Integration, and Automation prototype  
**Development environment:** Google Colab for YOLO training; Visual Studio Code (VS Code) on the local device for the application  
**Primary application:** Streamlit  
**Language:** Python

## 1. Project Summary

EALPR is a prototype that reads Egyptian vehicle license plates from uploaded images. A user submits **one image per request** through the Streamlit application or Telegram Bot. The system detects the plate, detects its characters, classifies each character, reconstructs the plate text, and stores the result with the original image and reading timestamp.

The system uses a dedicated computer-vision pipeline for recognition. The AI API Assistant uses `qwen/qwen3.8-27b`, a Groq-hosted multimodal model, to review the cropped plate as a second opinion and explain stored records and aggregate performance in natural language. The AI Assistant does not replace the recognition models and must not invent database statistics.

## 2. Problem Statement

Reading Egyptian license plates automatically is challenging because:

- The supported EALPR classes are 17 Arabic letters and 10 Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩), 27 classes in total.
- Characters may be arranged in separate letter and number regions.
- Plates may appear at different angles, sizes, lighting conditions, and image qualities.
- Some characters have similar visual shapes.
- A complete system must preserve the recognition result and its source image for later review.

## 3. Project Objectives

1. Detect a license plate in a vehicle image.
2. Detect individual characters inside the cropped plate.
3. Classify each detected character into the supported character classes.
4. Reconstruct the final plate text using a verified ordering rule.
5. Display the annotated image, extracted text, and confidence information.
6. Save successful and failed attempts with image reference, status, and timestamp.
7. Provide searchable recognition history and basic analytics.
8. Allow a Telegram Bot to submit one image to the same recognition service.
9. Provide an AI API Assistant that answers questions using actual database results.
10. Evaluate the complete pipeline on separately collected images with manually verified ground truth.

## 4. Scope

### In scope

- One image per recognition request.
- Egyptian license plates represented by the supported EALPR dataset classes.
- Three-stage recognition pipeline:
  - Plate detector.
  - Character detector.
  - Character classifier.
- Streamlit multi-page interface.
- SQLite database for the prototype.
- Local image storage with controlled access.
- Recognition history, status tracking, and CSV export.
- Telegram Bot integration.
- AI API Assistant for database-backed questions and summaries.
- Evaluation using manually labelled external test images.
- Development and testing in VS Code.

### Out of scope for the first version

- Live CCTV streams or video processing.
- Multiple images in one request or batch recognition.
- Automatic traffic enforcement or issuing violations.
- Identifying vehicle owners or querying private vehicle-registration records.
- Treating an uncertain prediction as a verified legal identity.
- Using a general-purpose LLM as the primary plate-reading model.
- Publicly exposing uploaded images or plate numbers.

## 5. Users and Main Workflows

### Workflow A — Streamlit recognition

1. Open the Recognition page.
2. Upload one vehicle image.
3. Validate the file type and image readability.
4. Run the shared recognition pipeline.
5. Display the detected plate region and extracted text.
6. Save the image reference, result, confidence, status, model version, and timestamp.
7. Allow the user to inspect the saved record.

### Workflow B — Telegram recognition

1. Send one image to the Telegram Bot.
2. The bot downloads the image to a controlled temporary or storage location.
3. The bot calls the same application service used by Streamlit.
4. The result is saved in the same database.
5. The bot replies with the extracted text and a clear status.
6. The record stores `source = telegram`.

### Workflow C — AI Assistant

1. The user asks a question in natural language.
2. The application maps the request to an approved analytics operation.
3. The database query returns actual records or aggregate values.
4. Only the required, minimized data is sent to the AI API.
5. The assistant explains the returned facts in natural language.
6. If the requested metric is unavailable, the assistant says so instead of guessing.

## 6. Dataset and Evaluation Data

The only training source is the EALPR dataset described in the project materials. It contains full vehicle images with plate annotations, cropped plates, and cropped characters whose filenames carry the symbol. Training runs in Google Colab; the final weights, class mapping, and metrics are downloaded to the local device and used from the VS Code project.

The project must keep these data groups separate:

- **Training/validation data:** used to train and select the models.
- **External test data:** separately collected vehicle/plate images, kept out of training and model selection.
- **Application history:** images submitted during normal use and their inference results.

Every external test image needs a manually verified ground-truth plate string before it can be used to calculate exact-match accuracy or character-level metrics. A prediction alone is not ground truth.

## 7. Success Criteria

The project is considered functionally complete when:

- A single valid image can pass through all three recognition stages.
- A missing plate or processing error is recorded as a failed attempt, not silently discarded.
- The app displays the result and saves a corresponding history record.
- Streamlit and Telegram call the same shared inference service.
- The AI Assistant answers only from database-backed results.
- Evaluation reports are generated from real predictions and verified labels.
- No accuracy, confidence, or performance result is fabricated.
- The project can be installed and run from VS Code by following the README.

## 8. Important Limitations

- Recognition quality depends on image quality, plate visibility, training data coverage, and the final character-ordering logic.
- Confidence scores are model estimates, not proof that a plate string is correct.
- External images may differ from the training distribution.
- The system is a prototype, not an official Egyptian vehicle-registration or law-enforcement system.
- Plate images and numbers may be sensitive identifying data. Store only what is needed, restrict access, and do not send images or full plate numbers to external AI services unless there is a clear need and the user has been informed.

## 9. Fixed Implementation Decisions

- YOLO training: Google Colab notebooks. Drive may hold checkpoints during training, but the demo uses downloaded local artifacts in `models/`.
- Application runtime: VS Code on the local device; Streamlit and Telegram run as separate local processes.
- AI model: `MODEL_NAME = "qwen/qwen3.8-27b"`. It is vision-capable, can see the plate crop sent for review, and reviews the plate crop as a second opinion and explains structured results/statistics supplied by the app.
- If several plates appear in one image, the MVP reads the highest-confidence plate and records a `multiple_plates_detected` warning.
- Submission date, team owners per stage, and Groq free-tier model availability must be filled in before Stage 0 is approved.

Accuracy priority: follow `05_ACCURACY_AND_OVERFITTING.md` for split discipline, early stopping, augmentation limits, metrics, and locked external testing.
