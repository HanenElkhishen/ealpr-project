"""History page: browse saved records, inspect one record, export CSV."""

from __future__ import annotations

import streamlit as st

from ealpr.config import RECORD_SOURCES, RECORD_STATUSES
from ealpr.services.recognition_service import resolve_stored_path
from ealpr.services.record_service import get_record, list_records, records_to_csv
from ealpr.ui.common import get_repository, get_settings, sidebar_status, status_label


def render() -> None:
    settings = get_settings()
    sidebar_status(settings)
    st.title("History")
    st.write("Every recognition attempt is saved here: successes, no-plate results, and errors.")
    repository = get_repository()

    col1, col2, col3 = st.columns(3)
    with col1:
        status_choice = st.selectbox("Status", ["All", *RECORD_STATUSES])
    with col2:
        source_choice = st.selectbox("Source", ["All", *RECORD_SOURCES])
    with col3:
        limit = st.number_input("Max rows", min_value=1, max_value=1000, value=100, step=10)

    records = list_records(
        repository,
        limit=int(limit),
        status=None if status_choice == "All" else status_choice,
        source=None if source_choice == "All" else source_choice,
    )
    if not records:
        st.info("No records match these filters.")
        return

    st.dataframe(
        [
            {
                "created_at (UTC)": r.get("created_at"),
                "source": r.get("source"),
                "status": r.get("status"),
                "plate_number": r.get("plate_number"),
                "processing_ms": r.get("processing_ms"),
                "ai_status": r.get("ai_status"),
                "record_id": r.get("record_id"),
            }
            for r in records
        ]
    )
    st.download_button(
        "Download CSV",
        data=records_to_csv(records),
        file_name="ealpr_history.csv",
        mime="text/csv",
    )

    st.divider()
    selected = st.selectbox("Inspect a record", [r["record_id"] for r in records])
    record = get_record(repository, selected)
    if record:
        _render_record(record, settings)


def _render_record(record: dict, settings) -> None:
    st.subheader(f"Record {record['record_id']}")
    status = record.get("status", "error")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", status_label(status))
    col2.metric("Plate", record.get("plate_number") or "-")
    col3.metric("Source", record.get("source") or "-")
    col4.metric("Processing ms", record.get("processing_ms") or 0)

    st.write(f"Created (UTC): {record.get('created_at')}")
    st.write(f"Model version: {record.get('model_version')}")
    st.write(f"Original filename: {record.get('original_filename') or '-'}")
    st.write(f"overall_confidence: {record.get('overall_confidence')} (not calibrated; kept None)")
    if record.get("error_message"):
        st.error(record["error_message"])
    if record.get("warnings_json"):
        st.caption("Warnings: " + ", ".join(record["warnings_json"]))

    left, right = st.columns(2)
    with left:
        annotated = resolve_stored_path(settings, record.get("annotated_image_path"))
        if annotated is not None:
            st.image(str(annotated), caption="Annotated image")
        else:
            st.caption("No annotated image for this record.")
    with right:
        crop = resolve_stored_path(settings, record.get("plate_crop_path"))
        if crop is not None:
            st.image(str(crop), caption="Plate crop")
        else:
            st.caption("No plate crop for this record.")

    characters = record.get("characters_json") or []
    if characters:
        st.dataframe(
            [
                {
                    "position": c.get("position"),
                    "character": c.get("character"),
                    "confidence": c.get("confidence"),
                    "detection_confidence": c.get("detection_confidence"),
                    "bbox": c.get("bbox"),
                }
                for c in characters
            ]
        )
    st.write(
        "AI review: "
        f"status={record.get('ai_status') or '-'}, "
        f"model={record.get('ai_model') or '-'}"
    )
    if record.get("ai_explanation"):
        st.write(record["ai_explanation"])
