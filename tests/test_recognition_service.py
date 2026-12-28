"""Tests for RecognitionService persistence with fake pipelines and fake models."""

from __future__ import annotations

import hashlib

from PIL import Image

from ealpr.data.repository import RecordRepository
from ealpr.services.recognition_service import RecognitionService, resolve_stored_path
from ealpr.vision.character_classifier import ClassifierSetupError, _clean_names
from ealpr.vision.detections import Box, CharacterResult, PipelineResult
from ealpr.vision.model_loader import (
    ModelBundleError,
    load_classes,
    load_model_bundle,
    missing_artifacts,
)


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def run(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


def success_result():
    return PipelineResult(
        status="success",
        plate_number="أب١",
        plate_bbox=Box(20, 30, 180, 70),
        plate_confidence=0.95,
        characters=[
            CharacterResult(0, "أ", 0.9, 0.85, Box(22, 33, 42, 58)),
            CharacterResult(1, "ب", 0.8, 0.85, Box(62, 33, 82, 58)),
            CharacterResult(2, "١", 0.7, 0.85, Box(102, 33, 122, 58)),
        ],
        warnings=["multiple_plates_detected"],
        plate_crop=Image.new("RGB", (176, 44), (1, 2, 3)),
        annotated_image=Image.new("RGB", (200, 100), (4, 5, 6)),
    )


def test_success_persists_record_and_images(settings, jpeg_bytes):
    repo = RecordRepository(settings.database_path)
    pipeline = FakePipeline(result=success_result())
    service = RecognitionService(settings, repo, pipeline=pipeline)

    response = service.recognize_bytes(jpeg_bytes, "car.jpg", source="streamlit")

    assert pipeline.calls == 1
    assert response.status == "success"
    assert response.plate_number == "أب١"
    assert response.overall_confidence is None
    assert response.source == "streamlit"
    assert response.model_version == "ealpr-v1"
    assert response.display_text == "Plate: أب١"
    assert repo.count() == 1

    record = repo.get(response.record_id)
    assert record["status"] == "success"
    assert record["image_hash"] == hashlib.sha256(jpeg_bytes).hexdigest()
    assert record["original_filename"] == "car.jpg"
    assert record["plate_bbox"] == [20.0, 30.0, 180.0, 70.0]
    assert len(record["characters_json"]) == 3
    assert record["warnings_json"] == ["multiple_plates_detected"]
    assert record["overall_confidence"] is None
    assert record["ai_status"] is None
    assert record["processing_ms"] is not None and record["processing_ms"] >= 0
    for path_key in ("image_path", "annotated_image_path", "plate_crop_path"):
        path = resolve_stored_path(settings, record[path_key])
        assert path is not None and path.exists(), path_key
        assert path.name.startswith(response.record_id)


def test_no_plate_is_persisted_without_annotated_images(settings, jpeg_bytes):
    repo = RecordRepository(settings.database_path)
    result = PipelineResult(status="no_plate", warnings=["no_plate_detected"])
    service = RecognitionService(settings, repo, pipeline=FakePipeline(result=result))

    response = service.recognize_bytes(jpeg_bytes, "car.jpg")
    assert response.status == "no_plate"
    assert response.plate_number is None
    assert response.annotated_image_path is None
    assert response.plate_crop_path is None
    record = repo.get(response.record_id)
    assert record["status"] == "no_plate"
    assert resolve_stored_path(settings, record["image_path"]) is not None


def test_pipeline_failure_is_persisted_as_error(settings, jpeg_bytes):
    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo, pipeline=FakePipeline(error=RuntimeError("boom")))

    response = service.recognize_bytes(jpeg_bytes, "car.jpg")
    assert response.status == "error"
    assert "RuntimeError: boom" in response.error_message
    assert response.plate_number is None
    record = repo.get(response.record_id)
    assert record["status"] == "error"
    assert "RuntimeError: boom" in record["error_message"]
    assert resolve_stored_path(settings, record["image_path"]) is not None


def test_invalid_upload_is_persisted_as_error(settings):
    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo, pipeline=FakePipeline(result=success_result()))

    response = service.recognize_bytes(b"hello", "notes.txt", source="streamlit")
    assert response.status == "error"
    assert "Unsupported file type" in response.error_message
    assert repo.count() == 1
    record = repo.get(response.record_id)
    assert record["status"] == "error"
    assert record["image_path"] == ""


def test_default_loader_reports_missing_classifier_weights(settings, jpeg_bytes):
    """Until ealpr_char_classifier_v1.pt is added, recognition fails with a clear setup error."""
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    # Only the class mapping exists; all three weights are missing.
    (settings.models_dir / "ealpr_char_classes.json").write_text(
        '{"classes": ["أ", "ب", "١"]}', encoding="utf-8"
    )
    assert missing_artifacts(settings) == [
        "ealpr_plate_detector_v1.pt",
        "ealpr_char_detector_v1.pt",
        "ealpr_char_classifier_v1.pt",
    ]
    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo)

    response = service.recognize_bytes(jpeg_bytes, "car.jpg")
    assert response.status == "error"
    assert "ModelBundleError" in response.error_message
    assert "ealpr_char_classifier_v1.pt" in response.error_message
    assert repo.count() == 1
    record = repo.get(response.record_id)
    assert record["status"] == "error"
    assert resolve_stored_path(settings, record["image_path"]) is not None


def test_loader_uses_injected_pipeline_loader(settings, jpeg_bytes):
    pipeline = FakePipeline(result=success_result())
    calls = {"n": 0}

    def loader():
        calls["n"] += 1
        return pipeline

    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo, pipeline_loader=loader)
    service.recognize_bytes(jpeg_bytes, "a.jpg")
    service.recognize_bytes(jpeg_bytes, "b.jpg")
    assert calls["n"] == 1  # pipeline is loaded once and reused
    assert pipeline.calls == 2
    assert repo.count() == 2


def test_recognize_path_saves_telegram_source(settings, tmp_path, jpeg_bytes):
    image_path = tmp_path / "tg.jpg"
    image_path.write_bytes(jpeg_bytes)
    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo, pipeline=FakePipeline(result=success_result()))
    response = service.recognize_path(image_path, source="telegram")
    assert response.source == "telegram"
    assert repo.get(response.record_id)["source"] == "telegram"


def test_load_model_bundle_lists_missing_files(settings):
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    try:
        load_model_bundle(settings)
    except ModelBundleError as exc:
        message = str(exc)
        assert "ealpr_plate_detector_v1.pt" in message
        assert "ealpr_char_classifier_v1.pt" in message
    else:
        raise AssertionError("load_model_bundle must fail when artifacts are missing")


def test_load_classes_and_classifier_name_prefix_strip(settings):
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (settings.models_dir / "ealpr_char_classes.json").write_text(
        '{"classes": ["أ", "ب", "١"]}', encoding="utf-8"
    )
    assert load_classes(settings) == ["أ", "ب", "١"]
    assert _clean_names({0: "00_أ", 1: "01_ب", 2: "02_١"}) == ["أ", "ب", "١"]
    assert ClassifierSetupError is not None
