"""Optional Groq AI Review: a second opinion on the cropped plate only.

The database record (YOLO result) is saved before this service is called and is
updated in place with the AI-review fields. The YOLO plate text is never modified.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping

from PIL import Image

from ealpr.config import Settings
from ealpr.data.repository import RecordRepository
from ealpr.services.recognition_service import resolve_stored_path

MAX_CROP_WIDTH = 1280
BACKOFF_SECONDS = 0.5
MAX_RETRY_AFTER_SECONDS = 60

SYSTEM_PROMPT = (
    "You are a second-opinion reviewer for Egyptian license plates. "
    "You only review the cropped plate image. Do not claim certainty. "
    "Reply only with JSON: {\"plate_text\": \"...\", \"notes\": \"...\"}. "
    "Use Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩) and Arabic letters. Keep notes short."
)


class GroqReviewError(RuntimeError):
    """A failed Groq call that should be stored as ai_status='failed'."""


class RateLimited(GroqReviewError):
    """Groq asked us to wait longer than the policy allows (or retries ran out on 429)."""


def _header(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == name.lower():
            return str(value)
    return None


def _retry_after_seconds(headers: Mapping[str, str] | None) -> int | None:
    raw = _header(headers, "Retry-After")
    if raw is None:
        return None
    try:
        return max(int(float(raw.strip())), 0)
    except ValueError:
        return None


def _extract_error(data) -> str:
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])[:200]
        if error:
            return str(error)[:200]
    return str(data)[:200]


def plate_crop_to_data_url(path, max_width: int = MAX_CROP_WIDTH) -> str:
    """Resize/compress the plate crop to at most 1280 px wide JPEG and encode as base64."""
    with Image.open(path) as img:
        image = img.convert("RGB")
    if image.width > max_width:
        ratio = max_width / image.width
        image = image.resize((max_width, max(int(image.height * ratio), 1)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def parse_review_content(content: str) -> str:
    """Validate the model reply as JSON {plate_text, notes} and format the explanation."""
    if not isinstance(content, str) or not content.strip():
        raise GroqReviewError("AI review returned an empty response.")
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise GroqReviewError("AI review returned an invalid format.")
    try:
        payload = json.loads(match.group(0))
    except ValueError as exc:
        raise GroqReviewError("AI review returned an invalid format.") from exc
    if not isinstance(payload, dict) or not payload.get("plate_text"):
        raise GroqReviewError("AI review returned an invalid format.")
    plate_text = str(payload["plate_text"]).strip()
    notes = str(payload.get("notes", "")).strip()
    explanation = f"AI second opinion: {plate_text}"
    if notes:
        explanation += f" — {notes}"
    return explanation


class AiReviewService:
    """Calls Groq with the plate crop, with timeout, retries, and honest failure states."""

    def __init__(self, settings: Settings, repository: RecordRepository):
        self.settings = settings
        self.repository = repository
        self._sleep = time.sleep

    def review(self, record_id: str) -> dict:
        record = self.repository.get(record_id)
        if record is None:
            raise ValueError(f"Unknown record: {record_id}")
        model = self.settings.groq_model
        crop_path = resolve_stored_path(self.settings, record.get("plate_crop_path"))
        if record.get("status") not in ("success", "low_confidence") or crop_path is None:
            self._store(record_id, "not_available", "AI Review needs a detected plate crop.", None)
            return self.repository.get(record_id)
        if not self.settings.groq_api_key:
            self._store(
                record_id,
                "not_configured",
                "GROQ_API_KEY is not set. AI Review is disabled.",
                model,
            )
            return self.repository.get(record_id)
        try:
            payload = self._build_payload(crop_path)
            data = self._call_with_retries(payload)
            explanation = parse_review_content(self._content_from_response(data))
        except RateLimited as exc:
            self._store(record_id, "rate_limited", str(exc), model)
        except GroqReviewError as exc:
            self._store(record_id, "failed", f"{exc} The YOLO result is unchanged.", model)
        else:
            self._store(record_id, "completed", explanation, model)
        return self.repository.get(record_id)

    def _store(self, record_id: str, status: str, explanation: str, model: str | None) -> None:
        self.repository.update_ai_review(record_id, status, explanation, model)

    def _build_payload(self, crop_path) -> dict:
        data_url = plate_crop_to_data_url(crop_path)
        return {
            "model": self.settings.groq_model,
            "temperature": 0.2,
            "max_completion_tokens": 256,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this plate crop as a second opinion."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }

    @staticmethod
    def _content_from_response(data) -> str:
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GroqReviewError("AI review returned an invalid response.") from exc

    def _call_with_retries(self, payload: dict) -> dict:
        attempts = max(int(self.settings.groq_max_retries), 0) + 1
        last_error = "AI review failed."
        for attempt in range(attempts):
            try:
                status, headers, data = self._send(payload)
            except (TimeoutError, OSError) as exc:
                last_error = f"AI review network error: {exc}"
                if attempt + 1 < attempts:
                    self._sleep(BACKOFF_SECONDS * (attempt + 1))
                    continue
                raise GroqReviewError(last_error) from exc
            if 200 <= status < 300:
                return data
            if status == 429:
                retry_after = _retry_after_seconds(headers)
                if retry_after is not None and retry_after <= MAX_RETRY_AFTER_SECONDS and attempt + 1 < attempts:
                    self._sleep(retry_after)
                    last_error = "Groq rate limit reached."
                    continue
                raise RateLimited("Groq rate limit reached. Try AI Review again later.")
            if 500 <= status < 600:
                last_error = f"AI review server error ({status})."
                if attempt + 1 < attempts:
                    self._sleep(BACKOFF_SECONDS * (attempt + 1))
                    continue
                raise GroqReviewError(last_error)
            message = _extract_error(data)
            if status in (401, 403):
                raise GroqReviewError(f"Groq authentication failed ({status}). Check GROQ_API_KEY.")
            raise GroqReviewError(f"Groq request failed ({status}): {message}")
        raise GroqReviewError(last_error)

    def _send(self, payload: dict) -> tuple[int, dict, dict]:
        """POST to Groq. Return (status, headers, json). Raises OSError/TimeoutError on network failure."""
        request = urllib.request.Request(
            self.settings.groq_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.groq_timeout_seconds) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), dict(resp.headers.items()), self._json_body(body)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            headers = dict(exc.headers.items()) if exc.headers else {}
            return int(exc.code), headers, self._json_body(body)

    @staticmethod
    def _json_body(body: str) -> dict:
        try:
            payload = json.loads(body)
            return payload if isinstance(payload, dict) else {"raw": payload}
        except ValueError:
            return {"error": {"message": body[:200]}}
