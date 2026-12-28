"""Central configuration for EALPR local application (Gate D)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_VERSION = "ealpr-v1"
PLATE_DETECTOR_FILE = "ealpr_plate_detector_v1.pt"
CHAR_DETECTOR_FILE = "ealpr_char_detector_v1.pt"
CHAR_CLASSIFIER_FILE = "ealpr_char_classifier_v1.pt"
CHAR_CLASSES_FILE = "ealpr_char_classes.json"

RECORD_STATUSES = ("success", "no_plate", "low_confidence", "error")
RECORD_SOURCES = ("streamlit", "telegram")
# ai_status is an AI-review state only; it is NOT a record status.
AI_STATUSES = ("completed", "failed", "rate_limited", "not_configured", "not_available")


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a local .env file without overriding real env vars."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_chat_ids(name: str) -> frozenset[int]:
    ids: set[int] = set()
    for part in os.getenv(name, "").split(","):
        part = part.strip()
        if part.lstrip("-").isdigit():
            ids.add(int(part))
    return frozenset(ids)


@dataclass
class Settings:
    """Runtime settings. Defaults are fixed in config; tune only on validation data."""

    project_root: Path = PROJECT_ROOT
    models_dir: Path = PROJECT_ROOT / "models"
    database_path: Path = PROJECT_ROOT / "database" / "ealpr.db"
    images_dir: Path = PROJECT_ROOT / "data" / "app_images"

    model_version: str = MODEL_VERSION
    plate_detector_file: str = PLATE_DETECTOR_FILE
    char_detector_file: str = CHAR_DETECTOR_FILE
    char_classifier_file: str = CHAR_CLASSIFIER_FILE
    char_classes_file: str = CHAR_CLASSES_FILE

    allowed_extensions: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
    max_upload_bytes: int = 10 * 1024 * 1024

    # Inference thresholds and pipeline rules (fixed here; tune on validation only).
    plate_conf_threshold: float = 0.25
    char_det_conf_threshold: float = 0.25
    char_cls_conf_threshold: float = 0.50
    crop_margin: float = 0.05
    char_dedup_iou: float = 0.50
    # Character reading order for Egyptian plates:
    # - "egyptian" (default): letters right-to-left (right block), then digits left-to-right
    # - "left_to_right": leftmost box first for every character
    # - "right_to_left": rightmost box first for every character
    char_order: str = "egyptian"
    min_plate_chars: int = 2
    max_plate_chars: int = 10

    # Groq AI Review (optional second opinion on the plate crop only).
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_timeout_seconds: int = 90
    groq_max_retries: int = 2
    groq_url: str = "https://api.groq.com/openai/v1/chat/completions"

    # Telegram bot (private, allow-listed chats).
    telegram_bot_token: str = ""
    telegram_allowed_chat_ids: frozenset[int] = field(default_factory=frozenset)

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> Settings:
        root = Path(project_root) if project_root else PROJECT_ROOT
        load_dotenv(root / ".env")
        return cls(
            project_root=root,
            models_dir=root / "models",
            database_path=Path(os.getenv("EALPR_DB_PATH", str(root / "database" / "ealpr.db"))),
            images_dir=Path(os.getenv("EALPR_IMAGES_DIR", str(root / "data" / "app_images"))),
            plate_conf_threshold=_env_float("EALPR_PLATE_CONF", 0.25),
            char_det_conf_threshold=_env_float("EALPR_CHAR_DET_CONF", 0.25),
            char_cls_conf_threshold=_env_float("EALPR_CHAR_CLS_CONF", 0.50),
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            groq_timeout_seconds=_env_int("GROQ_TIMEOUT_SECONDS", 90),
            groq_max_retries=_env_int("GROQ_MAX_RETRIES", 2),
            telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            telegram_allowed_chat_ids=_env_chat_ids("TELEGRAM_ALLOWED_CHAT_IDS"),
        )

    def model_file(self, filename: str) -> Path:
        return self.models_dir / filename
