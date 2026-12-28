"""Tests for SQLite repository and analytics."""

from __future__ import annotations

from ealpr.data.database import connect
from ealpr.data.repository import RecordRepository
from ealpr.services.analytics_service import build_summary, summary_text
from ealpr.services.record_service import record_summary_line, records_to_csv


def base_record(**overrides):
    record = {
        "record_id": "rec-1",
        "image_path": "data/app_images/rec-1_original.jpg",
        "image_hash": "abc",
        "original_filename": "car.jpg",
        "annotated_image_path": "data/app_images/rec-1_annotated.jpg",
        "plate_crop_path": "data/app_images/rec-1_plate.jpg",
        "plate_number": "أب١",
        "plate_bbox": [10.0, 20.0, 30.0, 40.0],
        "characters_json": [{"position": 0, "character": "أ", "confidence": 0.9}],
        "warnings_json": ["multiple_plates_detected"],
        "overall_confidence": None,
        "status": "success",
        "error_message": None,
        "source": "streamlit",
        "created_at": "2026-12-28T10:00:00+00:00",
        "model_version": "ealpr-v1",
        "processing_ms": 120,
        "correct_plate": None,
        "ai_status": None,
        "ai_explanation": None,
        "ai_model": None,
    }
    record.update(overrides)
    return record


def test_insert_get_and_decode_json(settings):
    repo = RecordRepository(settings.database_path)
    repo.insert(base_record())
    record = repo.get("rec-1")
    assert record is not None
    assert record["plate_number"] == "أب١"
    assert record["plate_bbox"] == [10.0, 20.0, 30.0, 40.0]
    assert record["characters_json"][0]["character"] == "أ"
    assert record["warnings_json"] == ["multiple_plates_detected"]
    assert record["status"] == "success" and record["source"] == "streamlit"
    assert repo.get("missing") is None


def test_database_uses_wal_mode(settings):
    RecordRepository(settings.database_path)
    conn = connect(settings.database_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"


def test_list_filters_and_orders_newest_first(settings):
    repo = RecordRepository(settings.database_path)
    repo.insert(base_record(record_id="r1", created_at="2026-12-28T09:00:00+00:00"))
    repo.insert(
        base_record(
            record_id="r2",
            status="no_plate",
            plate_number=None,
            source="telegram",
            created_at="2026-12-28T11:00:00+00:00",
        )
    )
    repo.insert(
        base_record(
            record_id="r3",
            status="error",
            plate_number=None,
            error_message="boom",
            created_at="2026-12-28T10:00:00+00:00",
        )
    )
    assert [r["record_id"] for r in repo.list()] == ["r2", "r3", "r1"]
    assert [r["record_id"] for r in repo.list(status="error")] == ["r3"]
    assert [r["record_id"] for r in repo.list(source="telegram")] == ["r2"]
    assert [r["record_id"] for r in repo.list(limit=1)] == ["r2"]
    assert repo.count() == 3


def test_update_ai_review_does_not_change_yolo_fields(settings):
    repo = RecordRepository(settings.database_path)
    repo.insert(base_record())
    repo.update_ai_review("rec-1", "completed", "AI second opinion: أب١", "qwen/qwen3.8-27b")
    record = repo.get("rec-1")
    assert record["ai_status"] == "completed"
    assert record["ai_explanation"] == "AI second opinion: أب١"
    assert record["ai_model"] == "qwen/qwen3.8-27b"
    assert record["plate_number"] == "أب١"
    assert record["status"] == "success"


def test_analytics_and_summary_text(settings):
    repo = RecordRepository(settings.database_path)
    repo.insert(base_record(record_id="r1", created_at="2026-12-28T09:00:00+00:00"))
    repo.insert(
        base_record(
            record_id="r2",
            status="no_plate",
            plate_number=None,
            created_at="2026-12-28T11:00:00+00:00",
        )
    )
    repo.insert(
        base_record(
            record_id="r3",
            status="error",
            plate_number=None,
            source="telegram",
            created_at="2026-12-27T11:00:00+00:00",
        )
    )
    summary = build_summary(repo, today="2026-12-28")
    assert summary.total == 3
    assert summary.today == 2
    assert summary.success == 1
    assert abs(summary.success_rate - 1 / 3) < 1e-9
    assert summary.by_status["success"] == 1
    assert summary.by_status["no_plate"] == 1
    assert summary.by_status["low_confidence"] == 0
    assert summary.by_status["error"] == 1
    assert summary.by_source == {"streamlit": 2, "telegram": 1}
    text = summary_text(summary)
    assert "Total records: 3" in text
    assert "Today (UTC): 2" in text
    assert "Successful reads: 1 (33.3%)" in text


def test_empty_repository_summary(settings):
    repo = RecordRepository(settings.database_path)
    summary = build_summary(repo)
    assert summary.total == 0
    assert summary.success_rate is None
    assert "No recognition records yet" in summary_text(summary)


def test_csv_export_and_summary_line(settings):
    record = base_record()
    csv_text = records_to_csv([record])
    lines = csv_text.splitlines()
    assert lines[0].startswith("record_id,created_at,source,status,plate_number")
    assert "rec-1" in lines[1]
    assert "أب١" in lines[1]
    assert "إ" not in csv_text  # sanity: json lists are serialized as text, not broken
    line = record_summary_line(record)
    assert "streamlit" in line and "أب١" in line
