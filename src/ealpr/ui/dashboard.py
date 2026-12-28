"""Dashboard & How It Works page: real database counts and system explanation."""

from __future__ import annotations

import streamlit as st

from ealpr.config import MODEL_VERSION
from ealpr.services.analytics_service import build_summary, summary_text
from ealpr.ui.common import get_repository, get_settings, load_metrics, sidebar_status


def _fmt(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


def render() -> None:
    settings = get_settings()
    sidebar_status(settings)
    st.title("Dashboard & How It Works")
    summary = build_summary(get_repository())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total records", summary.total)
    col2.metric("Today (UTC)", summary.today)
    col3.metric("Successful reads", summary.success)
    col4.metric(
        "Success rate",
        f"{summary.success_rate * 100:.1f}%" if summary.success_rate is not None else "n/a",
    )
    st.text(summary_text(summary))

    left, right = st.columns(2)
    with left:
        st.subheader("By status")
        st.dataframe(
            [{"status": k, "count": v} for k, v in sorted(summary.by_status.items())]
        )
    with right:
        st.subheader("By source")
        st.dataframe(
            [{"source": k, "count": v} for k, v in sorted(summary.by_source.items())]
        )

    st.divider()
    st.subheader("How it works")
    st.markdown(
        f"""
1. **Image validation**: file type (JPG, JPEG, PNG, WebP), size (max 10 MB), readability, EXIF orientation.
2. **Plate detection** (`{settings.plate_detector_file}`): finds plate boxes. The highest-confidence plate is read; several plates add a `multiple_plates_detected` warning.
3. **Plate crop**: selected plate box grown by {settings.crop_margin * 100:.0f}% margin.
4. **Character detection** (`{settings.char_detector_file}`): one class `char`; character boxes are deduplicated when IoU ≥ {settings.char_dedup_iou}.
5. **Character crop and classification** (`{settings.char_classifier_file}`): 27 classes (17 Arabic letters + 10 Arabic-Indic digits) from `ealpr_char_classes.json`.
6. **Text reconstruction**: characters are ordered `{settings.char_order}` (letters right-to-left, then digits left-to-right for Egyptian plates), then joined.
7. **Status**: `success`, `low_confidence` (a character confidence is below {settings.char_cls_conf_threshold} or no characters were found), `no_plate`, or `error`. Every attempt is saved in SQLite with its image paths and timestamp.
8. **AI Review (optional)**: Groq `{settings.groq_model}` reads only the plate crop as a second opinion. It never changes the YOLO result.
"""
    )
    st.caption(
        f"Model version: {MODEL_VERSION}. `overall_confidence` is None by design: there is no "
        "calibrated formula yet. Confidence scores are model estimates, not verified accuracy."
    )

    st.subheader("Recorded model metrics (from local metrics files)")
    any_metrics = False
    for title, filename in (
        ("Plate detector", "ealpr_plate_detector_v1_metrics.json"),
        ("Character detector", "ealpr_char_detector_v1_metrics.json"),
        ("Character classifier", "ealpr_char_classifier_v1_metrics.json"),
    ):
        payload = load_metrics(settings, filename)
        if not payload:
            st.write(f"{title}: metrics file not found yet.")
            continue
        any_metrics = True
        metrics = payload.get("metrics", {}) or {}
        st.markdown(f"**{title}** — epochs ran: {payload.get('epochs_ran', 'n/a')}")
        st.dataframe(
            [
                {"metric": key, "value": _fmt(value)}
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            ]
        )
    if not any_metrics:
        st.info("No metrics files found in models/.")
    st.caption(
        "These are validation metrics from the training runs, not accuracy on external test images."
    )
