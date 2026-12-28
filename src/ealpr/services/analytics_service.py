"""Database-backed analytics summary. All numbers are counted in Python/SQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from ealpr.config import RECORD_STATUSES
from ealpr.data.repository import RecordRepository


@dataclass
class AnalyticsSummary:
    total: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    by_source: dict[str, int] = field(default_factory=dict)
    today: int = 0
    success: int = 0
    success_rate: float | None = None


def build_summary(repository: RecordRepository, today: str | None = None) -> AnalyticsSummary:
    """Compute counts from stored records. ``today`` is a YYYY-MM-DD UTC date."""
    today = today or datetime.now(UTC).date().isoformat()
    total = repository.count()
    by_status = {status: repository.count_by("status").get(status, 0) for status in RECORD_STATUSES}
    # keep any unexpected status values visible instead of dropping them
    for status, count in repository.count_by("status").items():
        by_status.setdefault(status, count)
    by_source = repository.count_by("source")
    success = by_status.get("success", 0)
    rate = (success / total) if total else None
    return AnalyticsSummary(
        total=total,
        by_status=by_status,
        by_source=by_source,
        today=repository.count_created_on(today),
        success=success,
        success_rate=rate,
    )


def summary_text(summary: AnalyticsSummary) -> str:
    """Simple text summary of stored records (no LLM involved)."""
    if summary.total == 0:
        return "No recognition records yet. Upload an image in Read Plate or send one to the Telegram bot."
    lines = [
        f"Total records: {summary.total}",
        f"Today (UTC): {summary.today}",
        f"Successful reads: {summary.success} "
        f"({summary.success_rate * 100:.1f}%)" if summary.success_rate is not None else "Success rate: unavailable",
    ]
    statuses = ", ".join(f"{k}={v}" for k, v in sorted(summary.by_status.items()))
    sources = ", ".join(f"{k}={v}" for k, v in sorted(summary.by_source.items()))
    lines.append(f"By status: {statuses}")
    lines.append(f"By source: {sources}")
    return "\n".join(lines)
