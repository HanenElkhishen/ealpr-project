"""Read-side helpers for recognition records (history, detail, CSV export)."""

from __future__ import annotations

import csv
import io

from ealpr.data.repository import RecordRepository

CSV_COLUMNS = (
    "record_id",
    "created_at",
    "source",
    "status",
    "plate_number",
    "overall_confidence",
    "warnings_json",
    "error_message",
    "plate_bbox",
    "characters_json",
    "ai_status",
    "ai_explanation",
    "ai_model",
    "model_version",
    "processing_ms",
    "image_path",
    "annotated_image_path",
    "plate_crop_path",
)


def list_records(
    repository: RecordRepository,
    limit: int = 100,
    status: str | None = None,
    source: str | None = None,
) -> list[dict]:
    return repository.list(limit=limit, status=status, source=source)


def get_record(repository: RecordRepository, record_id: str) -> dict | None:
    return repository.get(record_id)


def records_to_csv(records: list[dict]) -> str:
    """Serialize records to CSV text (lists are written as JSON strings)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    for record in records:
        row = {}
        for column in CSV_COLUMNS:
            value = record.get(column)
            if isinstance(value, (list, dict)):
                import json

                value = json.dumps(value, ensure_ascii=False)
            row[column] = "" if value is None else value
        writer.writerow(row)
    return buffer.getvalue()


def record_summary_line(record: dict) -> str:
    """Short one-record summary used by Telegram /last."""
    plate = record.get("plate_number") or "-"
    return (
        f"{record.get('created_at', '')} | {record.get('source', '')} | "
        f"{record.get('status', '')} | {plate}"
    )
