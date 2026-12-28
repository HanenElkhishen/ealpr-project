"""Shared Streamlit helpers: cached settings/services, sidebar status, image helpers."""

from __future__ import annotations

import json

import streamlit as st

from ealpr.config import MODEL_VERSION, Settings
from ealpr.data.repository import RecordRepository
from ealpr.services.recognition_service import RecognitionService
from ealpr.vision.model_loader import missing_artifacts


@st.cache_resource
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource
def get_repository() -> RecordRepository:
    return RecordRepository(get_settings().database_path)


@st.cache_resource
def get_service() -> RecognitionService:
    """One shared service; the model bundle loads on the first recognition request."""
    return RecognitionService(get_settings(), get_repository())


def sidebar_status(settings: Settings) -> None:
    """Show model, Groq, and Telegram integration status in the sidebar."""
    with st.sidebar:
        st.header("Integration status")
        missing = missing_artifacts(settings)
        if missing:
            st.error("Models: missing " + ", ".join(missing))
        else:
            st.success(f"Models: ready ({MODEL_VERSION})")
        groq_ready = bool(settings.groq_api_key)
        st.write(f"Groq AI Review: {'configured' if groq_ready else 'not configured'}")
        telegram_ready = bool(settings.telegram_bot_token and settings.telegram_allowed_chat_ids)
        st.write(f"Telegram bot: {'configured' if telegram_ready else 'not configured'}")
        st.caption(
            "Telegram runs as a separate local process. "
            "AI Review is optional and only sends the plate crop."
        )


def status_label(status: str) -> str:
    return {
        "success": "Success",
        "low_confidence": "Low confidence",
        "no_plate": "No plate",
        "error": "Error",
    }.get(status, status)


def load_metrics(settings: Settings, filename: str) -> dict | None:
    """Read a metrics JSON file if it exists (actual recorded values only)."""
    path = settings.model_file(filename)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
