"""Read Plate page: upload one image, read it once per button click, show result."""

from __future__ import annotations

import hashlib

import streamlit as st

from ealpr.config import Settings
from ealpr.services.ai_review_service import AiReviewService
from ealpr.services.recognition_service import resolve_stored_path
from ealpr.ui.common import (
    get_repository,
    get_service,
    get_settings,
    sidebar_status,
    status_label,
)
from ealpr.vision.model_loader import missing_artifacts


def _upload_key(uploaded) -> str:
    digest = hashlib.sha1(uploaded.getvalue()).hexdigest()[:12]
    return f"{uploaded.name}:{uploaded.size}:{digest}"


def render() -> None:
    settings = get_settings()
    sidebar_status(settings)
    st.title("Read Plate")
    st.write(
        "Upload one vehicle image (JPG, JPEG, PNG, or WebP, max 10 MB). "
        "The three YOLO models detect the plate, detect its characters, classify each character, "
        "and save the result to History."
    )
    missing = missing_artifacts(settings)
    if missing:
        st.warning(
            "Model bundle is incomplete. Missing in models/: "
            + ", ".join(missing)
            + ". Recognition will be saved as an error until these files are added."
        )

    uploaded = st.file_uploader("Vehicle image", type=list(settings.allowed_extensions))
    last = st.session_state.get("last_result")

    if uploaded is not None:
        key = _upload_key(uploaded)
        if st.button("Read Plate", type="primary"):
            with st.spinner("Reading the plate..."):
                response = get_service().recognize_bytes(
                    uploaded.getvalue(), uploaded.name, source="streamlit"
                )
            last = {"key": key, "record": response.to_dict()}
            st.session_state["last_result"] = last
        elif last is not None and last.get("key") != key:
            # A different file was chosen; do not show a stale result.
            last = None

    if last is not None:
        _render_record(last["record"], settings)


def _render_record(record: dict, settings: Settings) -> None:
    st.divider()
    status = record.get("status", "error")
    label = status_label(status)
    record_id = record["record_id"]
    if status == "success":
        st.success(f"{label}: {record.get('plate_number')}")
    elif status == "low_confidence":
        st.warning(f"{label}: {record.get('plate_number') or 'no characters read'}")
    elif status == "no_plate":
        st.info(label)
    else:
        st.error(f"{label}: {record.get('error_message') or 'processing failed'}")

    if record.get("plate_number"):
        st.markdown(f"## {record['plate_number']}")

    left, right = st.columns(2)
    with left:
        annotated = resolve_stored_path(settings, record.get("annotated_image_path"))
        if annotated is not None:
            st.image(str(annotated), caption="Annotated image (plate box in green)")
    with right:
        crop = resolve_stored_path(settings, record.get("plate_crop_path"))
        if crop is not None:
            st.image(str(crop), caption="Plate crop")

    characters = record.get("characters") or []
    if characters:
        st.write("Per-character results (classifier confidence is not accuracy):")
        st.dataframe(
            [
                {
                    "position": item.get("position", ""),
                    "character": item.get("character", ""),
                    "confidence": round(float(item.get("confidence", 0.0)), 4),
                    "detection_confidence": round(
                        float(item.get("detection_confidence", 0.0)), 4
                    ),
                }
                for item in characters
            ]
        )
    warnings = record.get("warnings") or []
    if warnings:
        st.caption("Warnings: " + ", ".join(warnings))
    st.caption(
        f"Record {record_id} | source: {record.get('source')} | "
        f"model: {record.get('model_version')} | created (UTC): {record.get('created_at')} | "
        f"processing: {record.get('processing_ms')} ms | overall_confidence: none"
    )

    _render_ai_review(record, settings)


def _render_ai_review(record: dict, settings: Settings) -> None:
    st.divider()
    st.subheader("AI Review (optional second opinion)")
    st.caption(
        "AI Review sends only the cropped plate to Groq. It never changes the YOLO result."
    )
    record_id = record["record_id"]
    fresh = get_repository().get(record_id) or {}
    crop_path = resolve_stored_path(settings, record.get("plate_crop_path"))
    can_review = record.get("status") in ("success", "low_confidence") and crop_path is not None
    if not can_review:
        st.write("AI Review is available only when a plate crop exists.")
    else:
        if not settings.groq_api_key:
            st.info("Set GROQ_API_KEY in .env to enable AI Review.")
        if st.button("AI Review with Groq"):
            with st.spinner("Asking Groq for a second opinion..."):
                try:
                    fresh = AiReviewService(settings, get_repository()).review(record_id)
                except Exception as exc:  # noqa: BLE001 - show a safe message
                    st.error(f"AI Review failed: {type(exc).__name__}")
                else:
                    fresh = fresh or {}
    if fresh.get("ai_status"):
        st.write(f"AI status: `{fresh['ai_status']}`")
        if fresh.get("ai_model"):
            st.caption(f"AI model: {fresh['ai_model']}")
        if fresh.get("ai_explanation"):
            st.write(fresh["ai_explanation"])
