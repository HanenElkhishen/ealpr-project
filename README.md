# EALPR Project

Egyptian license plate recognition prototype.

- YOLO models are trained in Google Colab.
- Downloaded weights are used locally in VS Code.
- Streamlit and Telegram share one recognition service.
- Groq `qwen/qwen3.8-27b` is used only for AI Review.
- Accuracy and overfitting rules are in `05_ACCURACY_AND_OVERFITTING.md`.

## Run locally (Windows, Python 3.11)

```bash
# 1) install dependencies (ultralytics pulls torch)
.venv/Scripts/python.exe -m pip install -r requirements.txt

# 2) local settings: copy .env.example to .env and fill values
#    (GROQ_API_KEY optional; TELEGRAM_BOT_TOKEN + TELEGRAM_ALLOWED_CHAT_IDS for the bot)

# 3) Streamlit app: Read Plate, History, Dashboard & How It Works
.venv/Scripts/python.exe -m streamlit run app.py

# 4) Telegram bot (separate process, private allow-listed chats)
.venv/Scripts/python.exe scripts/run_telegram_bot.py

# 5) tests and lint (tests use fake models; no network calls)
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m ruff check src tests app.py scripts
```

Model files must be in `models/`: `ealpr_plate_detector_v1.pt`, `ealpr_char_detector_v1.pt`,
`ealpr_char_classifier_v1.pt`, `ealpr_char_classes.json`. The app shows a clear setup message
if a file is missing.

Uploaded images are stored in `data/app_images/` and records in `database/ealpr.db` (both ignored by Git).
