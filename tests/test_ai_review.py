"""Tests for Groq AI Review with a faked transport (no network, no real API calls)."""

from __future__ import annotations

import base64
import io
import json

import pytest
from PIL import Image

from ealpr.config import Settings
from ealpr.data.repository import RecordRepository
from ealpr.services.ai_review_service import (
    AiReviewService,
    parse_review_content,
    plate_crop_to_data_url,
)


def make_service(settings: Settings, **overrides) -> tuple[AiReviewService, RecordRepository]:
    values = {
        "groq_api_key": "test-key",
        "groq_model": "qwen/qwen3.8-27b",
        "groq_timeout_seconds": 90,
        "groq_max_retries": 2,
    }
    values.update(overrides)
    for key, value in values.items():
        setattr(settings, key, value)
    repo = RecordRepository(settings.database_path)
    return AiReviewService(settings, repo), repo


def insert_record(repo: RecordRepository, settings: Settings, **overrides) -> str:
    crop = settings.images_dir / "rec1_plate.jpg"
    crop.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2000, 200), (255, 255, 255)).save(crop, format="JPEG")
    record = {
        "record_id": "rec1",
        "image_path": "data/app_images/rec1_original.jpg",
        "plate_crop_path": "data/app_images/rec1_plate.jpg",
        "plate_number": "أب١",
        "plate_bbox": [10.0, 10.0, 100.0, 40.0],
        "characters_json": [],
        "warnings_json": [],
        "status": "success",
        "source": "streamlit",
        "created_at": "2026-12-28T10:00:00+00:00",
        "model_version": "ealpr-v1",
    }
    record.update(overrides)
    repo.insert(record)
    return record["record_id"]


def ok_response(content: str):
    return (200, {}, {"choices": [{"message": {"content": content}}]})


def test_success_updates_only_ai_fields_and_sends_crop_only(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    captured = {}

    def fake_send(payload):
        captured["payload"] = payload
        return ok_response(json.dumps({"plate_text": "أب١", "notes": "clear"}))

    service._send = fake_send
    record = service.review(record_id)

    assert record["ai_status"] == "completed"
    assert record["ai_explanation"].startswith("AI second opinion: أب١")
    assert "clear" in record["ai_explanation"]
    assert record["ai_model"] == "qwen/qwen3.8-27b"
    # the YOLO result is unchanged
    assert record["plate_number"] == "أب١"
    assert record["status"] == "success"

    payload = captured["payload"]
    assert payload["model"] == "qwen/qwen3.8-27b"
    assert payload["temperature"] == 0.2
    assert payload["max_completion_tokens"] == 256
    assert payload["reasoning_effort"] == "none"
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    content = messages[1]["content"]
    image_parts = [part for part in content if part.get("type") == "image_url"]
    assert len(image_parts) == 1
    data_url = image_parts[0]["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as sent:
        assert sent.format == "JPEG"
        assert sent.width == 1280  # resized from 2000 px
    # only the plate crop is in the payload (one image, no full car image)
    assert len(image_parts) == 1


def test_invalid_ai_format_keeps_yolo_result(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    service._send = lambda payload: ok_response("I cannot read this plate.")
    record = service.review(record_id)
    assert record["ai_status"] == "failed"
    assert "invalid format" in record["ai_explanation"]
    assert "YOLO result is unchanged" in record["ai_explanation"]
    assert record["plate_number"] == "أب١"
    assert record["status"] == "success"


def test_empty_ai_content_fails(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    service._send = lambda payload: ok_response("")
    record = service.review(record_id)
    assert record["ai_status"] == "failed"
    assert record["plate_number"] == "أب١"


def test_missing_api_key_does_not_call_network(settings):
    service, repo = make_service(settings, groq_api_key="")
    record_id = insert_record(repo, settings)

    def boom(payload):
        raise AssertionError("network must not be called without GROQ_API_KEY")

    service._send = boom
    record = service.review(record_id)
    assert record["ai_status"] == "not_configured"
    assert record["plate_number"] == "أب١"


def test_no_plate_crop_returns_not_available(settings):
    service, repo = make_service(settings)
    record_id = insert_record(
        repo, settings, plate_crop_path=None, plate_number=None, status="no_plate"
    )

    def boom(payload):
        raise AssertionError("AI Review must not call the API without a plate crop")

    service._send = boom
    record = service.review(record_id)
    assert record["ai_status"] == "not_available"
    assert record["status"] == "no_plate"


def test_rate_limited_retry_after_over_60_marks_rate_limited(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    sleeps = []
    service._sleep = sleeps.append
    calls = []

    def fake_send(payload):
        calls.append(1)
        return (429, {"Retry-After": "120"}, {"error": {"message": "slow down"}})

    service._send = fake_send
    record = service.review(record_id)
    assert record["ai_status"] == "rate_limited"
    assert record["status"] == "success"  # rate_limited is not a record status
    assert record["plate_number"] == "أب١"
    assert sleeps == []  # must not sleep more than 60 seconds
    assert len(calls) == 1


def test_rate_limited_short_retry_after_then_success(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    sleeps = []
    service._sleep = sleeps.append
    responses = [
        (429, {"Retry-After": "1"}, {"error": {"message": "slow down"}}),
        ok_response(json.dumps({"plate_text": "أب١", "notes": "ok"})),
    ]
    service._send = lambda payload: responses.pop(0)

    record = service.review(record_id)
    assert record["ai_status"] == "completed"
    assert sleeps == [1]


def test_server_error_is_retried_then_succeeds(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    sleeps = []
    service._sleep = sleeps.append
    responses = [
        (503, {}, {"error": {"message": "unavailable"}}),
        (502, {}, {"error": {"message": "bad gateway"}}),
        ok_response(json.dumps({"plate_text": "أب١", "notes": "ok"})),
    ]
    service._send = lambda payload: responses.pop(0)
    record = service.review(record_id)
    assert record["ai_status"] == "completed"
    assert len(sleeps) == 2


def test_server_error_is_retried_at_most_max_retries(settings):
    service, repo = make_service(settings, groq_max_retries=2)
    record_id = insert_record(repo, settings)
    sleeps = []
    service._sleep = sleeps.append
    calls = []

    def fake_send(payload):
        calls.append(1)
        return (503, {}, {"error": {"message": "unavailable"}})

    service._send = fake_send
    record = service.review(record_id)
    assert record["ai_status"] == "failed"
    assert len(calls) == 3  # 1 initial try + 2 retries
    assert len(sleeps) == 2
    assert record["plate_number"] == "أب١"


def test_auth_error_is_not_retried(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    calls = []

    def fake_send(payload):
        calls.append(1)
        return (401, {}, {"error": {"message": "invalid api key"}})

    service._send = fake_send
    record = service.review(record_id)
    assert record["ai_status"] == "failed"
    assert "authentication failed" in record["ai_explanation"]
    assert len(calls) == 1  # never retry auth errors


def test_network_error_is_retried(settings):
    service, repo = make_service(settings)
    record_id = insert_record(repo, settings)
    sleeps = []
    service._sleep = sleeps.append
    calls = []

    def fake_send(payload):
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("timed out")
        return ok_response(json.dumps({"plate_text": "أب١", "notes": "ok"}))

    service._send = fake_send
    record = service.review(record_id)
    assert record["ai_status"] == "completed"
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_unknown_record_raises(settings):
    service, _ = make_service(settings)
    with pytest.raises(ValueError):
        service.review("does-not-exist")


def test_parse_review_content_accepts_code_fence():
    content = '```json\n{"plate_text": "أب١", "notes": "clear"}\n```'
    assert parse_review_content(content) == "AI second opinion: أب١ — clear"


def test_plate_crop_to_data_url_resizes_small_crops_not_upscaled(tmp_path):
    path = tmp_path / "small.jpg"
    Image.new("RGB", (300, 100), (1, 2, 3)).save(path)
    data_url = plate_crop_to_data_url(path)
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as sent:
        assert sent.width == 300
