"""Shared recognition service used by Streamlit and Telegram."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from ealpr.config import Settings
from ealpr.data.repository import RecordRepository
from ealpr.utils.image_validation import ImageValidationError, validate_image_bytes
from ealpr.vision.pipeline import RecognitionPipeline


@dataclass
class RecognitionResponse:
    record_id: str
    status: str
    plate_number: str | None
    overall_confidence: float | None
    annotated_image_path: str | None
    plate_crop_path: str | None
    created_at: str
    source: str
    model_version: str
    warnings: list[str] = field(default_factory=list)
    characters: list[dict] = field(default_factory=list)
    error_message: str | None = None
    processing_ms: int | None = None
    display_text: str = ""

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "status": self.status,
            "plate_number": self.plate_number,
            "overall_confidence": self.overall_confidence,
            "annotated_image_path": self.annotated_image_path,
            "plate_crop_path": self.plate_crop_path,
            "created_at": self.created_at,
            "source": self.source,
            "model_version": self.model_version,
            "warnings": list(self.warnings),
            "characters": list(self.characters),
            "error_message": self.error_message,
            "processing_ms": self.processing_ms,
        }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _relative_to_root(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_stored_path(settings: Settings, stored: str | None) -> Path | None:
    """Turn a stored path (relative to project root or absolute) into an existing path."""
    if not stored:
        return None
    path = Path(stored)
    if not path.is_absolute():
        path = settings.project_root / path
    return path if path.exists() else None


class RecognitionService:
    """Validate the image, run the pipeline, save images, and persist every attempt."""

    def __init__(
        self,
        settings: Settings,
        repository: RecordRepository,
        pipeline: object | None = None,
        pipeline_loader: Callable[[], RecognitionPipeline] | None = None,
    ):
        self.settings = settings
        self.repository = repository
        self._pipeline = pipeline
        self._pipeline_loader = pipeline_loader
        self._loaded = pipeline is not None

    def _get_pipeline(self):
        if not self._loaded:
            if self._pipeline_loader is not None:
                self._pipeline = self._pipeline_loader()
            else:
                from ealpr.vision.model_loader import load_model_bundle

                self._pipeline = RecognitionPipeline(
                    **_bundle_kwargs(load_model_bundle(self.settings)),
                    settings=self.settings,
                )
            self._loaded = True
        return self._pipeline

    def _save_image(self, image: Image.Image, record_id: str, suffix: str) -> Path:
        self.settings.images_dir.mkdir(parents=True, exist_ok=True)
        path = self.settings.images_dir / f"{record_id}_{suffix}.jpg"
        image.convert("RGB").save(path, format="JPEG", quality=95)
        return path

    def recognize_bytes(
        self,
        data: bytes,
        filename: str,
        source: str = "streamlit",
    ) -> RecognitionResponse:
        record_id = uuid.uuid4().hex
        created_at = _utc_now()
        start = time.perf_counter()
        base = {
            "record_id": record_id,
            "image_path": "",
            "image_hash": None,
            "original_filename": filename,
            "annotated_image_path": None,
            "plate_crop_path": None,
            "plate_number": None,
            "plate_bbox": None,
            "characters_json": [],
            "warnings_json": [],
            "overall_confidence": None,
            "status": "error",
            "error_message": None,
            "source": source,
            "created_at": created_at,
            "model_version": self.settings.model_version,
            "processing_ms": None,
            "correct_plate": None,
            "ai_status": None,
            "ai_explanation": None,
            "ai_model": None,
        }

        try:
            validated = validate_image_bytes(data, filename, self.settings)
        except ImageValidationError as exc:
            base["processing_ms"] = int((time.perf_counter() - start) * 1000)
            base["error_message"] = str(exc)
            self.repository.insert(base)
            return self._response_from_record(base)

        original_path = self._save_image(validated.image, record_id, "original")
        base["image_path"] = _relative_to_root(original_path, self.settings.project_root)
        base["image_hash"] = validated.sha256

        try:
            pipeline = self._get_pipeline()
            result = pipeline.run(validated.image)
        except Exception as exc:  # noqa: BLE001 - every failure must be recorded
            base["processing_ms"] = int((time.perf_counter() - start) * 1000)
            base["status"] = "error"
            base["error_message"] = f"{type(exc).__name__}: {exc}"
            self.repository.insert(base)
            return self._response_from_record(base)

        if result.annotated_image is not None:
            annotated_path = self._save_image(result.annotated_image, record_id, "annotated")
            base["annotated_image_path"] = _relative_to_root(
                annotated_path, self.settings.project_root
            )
        if result.plate_crop is not None:
            crop_path = self._save_image(result.plate_crop, record_id, "plate")
            base["plate_crop_path"] = _relative_to_root(crop_path, self.settings.project_root)

        base["status"] = result.status
        base["plate_number"] = result.plate_number
        base["overall_confidence"] = result.overall_confidence
        base["plate_bbox"] = result.plate_bbox.to_list() if result.plate_bbox else None
        base["characters_json"] = [item.to_dict() for item in result.characters]
        base["warnings_json"] = list(result.warnings)
        base["processing_ms"] = int((time.perf_counter() - start) * 1000)
        self.repository.insert(base)
        return self._response_from_record(base)

    def recognize_path(self, path: Path, source: str = "streamlit") -> RecognitionResponse:
        path = Path(path)
        return self.recognize_bytes(path.read_bytes(), path.name, source=source)

    def _response_from_record(self, record: dict) -> RecognitionResponse:
        status = record["status"]
        return RecognitionResponse(
            record_id=record["record_id"],
            status=status,
            plate_number=record.get("plate_number"),
            overall_confidence=record.get("overall_confidence"),
            annotated_image_path=record.get("annotated_image_path"),
            plate_crop_path=record.get("plate_crop_path"),
            created_at=record["created_at"],
            source=record["source"],
            model_version=record["model_version"],
            warnings=list(record.get("warnings_json") or []),
            characters=list(record.get("characters_json") or []),
            error_message=record.get("error_message"),
            processing_ms=record.get("processing_ms"),
            display_text=format_status_text(status, record.get("plate_number"), record.get("error_message")),
        )


def format_status_text(status: str, plate_number: str | None, error_message: str | None = None) -> str:
    """One-line human-readable summary shared by Streamlit and Telegram."""
    if status == "success":
        return f"Plate: {plate_number}"
    if status == "low_confidence":
        if plate_number:
            return f"Low confidence plate: {plate_number}"
        return "Low confidence: no characters were read."
    if status == "no_plate":
        return "No plate was found in the image."
    return f"Error: {error_message or 'processing failed'}"


def _bundle_kwargs(bundle) -> dict:
    return {
        "plate_detector": bundle.plate_detector,
        "character_detector": bundle.character_detector,
        "character_classifier": bundle.character_classifier,
    }
