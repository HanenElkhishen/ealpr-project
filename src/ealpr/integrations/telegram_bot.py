"""Private Telegram bot that calls the shared recognition service via long polling.

Run as a separate local process: python scripts/run_telegram_bot.py
The bot token is read from TELEGRAM_BOT_TOKEN and is never logged or printed.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from ealpr.config import Settings
from ealpr.data.repository import RecordRepository
from ealpr.services.analytics_service import build_summary, summary_text
from ealpr.services.recognition_service import (
    RecognitionResponse,
    RecognitionService,
    resolve_stored_path,
)

logger = logging.getLogger("ealpr.telegram")

HELP_TEXT = (
    "Send one vehicle image as a photo to read its plate.\n"
    "Commands:\n"
    "/start - how to use this bot\n"
    "/last - the latest saved record\n"
    "/stats - simple counts from saved records"
)


class TelegramError(RuntimeError):
    """Telegram API returned ok=false or a transport failure happened."""


def encode_multipart(fields: dict, files: dict) -> tuple[bytes, str]:
    """Build a multipart/form-data body. files: {field: (filename, bytes, content_type)}."""
    boundary = f"----ealpr{uuid.uuid4().hex}"
    lines: list[bytes] = []
    for name, value in fields.items():
        lines.append(f"--{boundary}".encode())
        lines.append(f'Content-Disposition: form-data; name="{name}"'.encode())
        lines.append(b"")
        lines.append(str(value).encode("utf-8"))
    for name, (filename, content, content_type) in files.items():
        lines.append(f"--{boundary}".encode())
        lines.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"'.encode()
        )
        lines.append(f"Content-Type: {content_type}".encode())
        lines.append(b"")
        lines.append(content)
    lines.append(f"--{boundary}--".encode())
    lines.append(b"")
    body = b"\r\n".join(lines)
    return body, f"multipart/form-data; boundary={boundary}"


class TelegramApi:
    """Minimal Telegram Bot API client using urllib (no extra dependency)."""

    def __init__(self, token: str, timeout: int = 30):
        self._base = f"https://api.telegram.org/bot{token}"
        self.timeout = timeout

    def _post(
        self,
        method: str,
        data: dict | None = None,
        files: dict | None = None,
        timeout: int | None = None,
    ):
        url = f"{self._base}/{method}"
        if files:
            body, content_type = encode_multipart(data or {}, files)
        else:
            body = urllib.parse.urlencode(data or {}).encode("utf-8")
            content_type = "application/x-www-form-urlencoded"
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": content_type}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise TelegramError(f"Telegram HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TelegramError(f"Telegram network error: {type(exc).__name__}") from exc
        except ValueError as exc:
            raise TelegramError("Telegram returned invalid JSON.") from exc
        if not isinstance(payload, dict) or not payload.get("ok"):
            description = payload.get("description") if isinstance(payload, dict) else ""
            raise TelegramError(f"Telegram error: {description or 'unknown'}")
        return payload.get("result")

    def get_updates(self, offset: int | None = None, timeout: int = 25) -> list[dict]:
        data: dict = {"timeout": timeout, "allowed_updates": json.dumps(["message"])}
        if offset is not None:
            data["offset"] = offset
        return self._post("getUpdates", data, timeout=timeout + 10) or []

    def send_message(self, chat_id: int, text: str) -> None:
        self._post("sendMessage", {"chat_id": chat_id, "text": text[:4096]})

    def send_photo(self, chat_id: int, photo_path: Path, caption: str | None = None) -> None:
        content = Path(photo_path).read_bytes()
        data = {"chat_id": chat_id}
        if caption:
            data["caption"] = caption[:1024]
        self._post("sendPhoto", data, files={"photo": (Path(photo_path).name, content, "image/jpeg")})

    def download_file(self, file_id: str) -> bytes:
        info = self._post("getFile", {"file_id": file_id})
        file_path = (info or {}).get("file_path")
        if not file_path:
            raise TelegramError("Telegram did not return a file path.")
        url = f"{self._base}/file/{file_path}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TelegramError(f"Telegram file download failed: {type(exc).__name__}") from exc


def _format_response(response: RecognitionResponse) -> str:
    lines = [response.display_text, f"Status: {response.status}"]
    if response.characters:
        chars = ", ".join(
            f"{item.get('character', '?')} ({float(item.get('confidence', 0.0)):.2f})"
            for item in response.characters
        )
        lines.append(f"Characters: {chars}")
    if response.warnings:
        lines.append("Warnings: " + ", ".join(response.warnings))
    if response.status == "error" and response.error_message:
        lines.append(f"Details: {response.error_message}")
    lines.append(f"Record: {response.record_id}")
    return "\n".join(lines)[:4096]


class TelegramBot:
    """Transport and message formatting only; recognition goes through RecognitionService."""

    def __init__(
        self,
        api,
        service: RecognitionService,
        repository: RecordRepository,
        settings: Settings,
    ):
        self.api = api
        self.service = service
        self.repository = repository
        self.settings = settings

    def is_allowed(self, chat_id: int) -> bool:
        return int(chat_id) in self.settings.telegram_allowed_chat_ids

    def handle_update(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") or {}
        if "id" not in chat:
            return
        chat_id = int(chat["id"])
        if not self.is_allowed(chat_id):
            self.api.send_message(chat_id, "This bot is private. This chat is not allowed.")
            return
        if message.get("text"):
            self._handle_text(chat_id, str(message["text"]).strip())
        elif message.get("photo"):
            self._handle_photo(chat_id, message["photo"])
        else:
            self.api.send_message(chat_id, "Send one vehicle image as a photo.\n\n" + HELP_TEXT)

    def _handle_text(self, chat_id: int, text: str) -> None:
        command = text.split()[0].split("@")[0].lower() if text else ""
        if command == "/start":
            self.api.send_message(chat_id, "EALPR private bot.\n\n" + HELP_TEXT)
        elif command == "/last":
            records = self.repository.list(limit=1)
            if not records:
                self.api.send_message(chat_id, "No records yet. Send one vehicle photo first.")
                return
            record = records[0]
            plate = record.get("plate_number") or "-"
            self.api.send_message(
                chat_id,
                "Latest record:\n"
                f"Plate: {plate}\n"
                f"Status: {record.get('status')}\n"
                f"Source: {record.get('source')}\n"
                f"Time (UTC): {record.get('created_at')}\n"
                f"Record: {record.get('record_id')}",
            )
        elif command == "/stats":
            summary = build_summary(self.repository)
            self.api.send_message(chat_id, summary_text(summary))
        else:
            self.api.send_message(chat_id, HELP_TEXT)

    def _handle_photo(self, chat_id: int, photos: list[dict]) -> None:
        photo = max(
            photos,
            key=lambda p: (
                int(p.get("width", 0)) * int(p.get("height", 0)),
                int(p.get("file_size", 0) or 0),
            ),
        )
        file_id = photo.get("file_id")
        if not file_id:
            self.api.send_message(chat_id, "Could not read the photo from Telegram.")
            return
        try:
            data = self.api.download_file(str(file_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Telegram file download failed: %s", type(exc).__name__)
            self.api.send_message(chat_id, "Could not download the image from Telegram. Try again.")
            return
        filename = f"telegram_{str(file_id)[:40]}.jpg"
        try:
            response = self.service.recognize_bytes(data, filename=filename, source="telegram")
        except Exception as exc:
            logger.exception("Recognition call failed")
            self.api.send_message(chat_id, f"Processing failed: {type(exc).__name__}")
            return
        self.api.send_message(chat_id, _format_response(response))
        annotated = resolve_stored_path(self.settings, response.annotated_image_path)
        if annotated is not None:
            try:
                self.api.send_photo(chat_id, annotated, caption="Annotated result")
            except Exception as exc:  # noqa: BLE001 - text result already sent
                logger.warning("Telegram sendPhoto failed: %s", type(exc).__name__)

    def run_forever(self, poll_timeout: int = 25) -> None:
        offset: int | None = None
        logger.info("Telegram bot polling started.")
        while True:
            try:
                updates = self.api.get_updates(offset=offset, timeout=poll_timeout)
            except KeyboardInterrupt:
                logger.info("Telegram bot stopped.")
                return
            except Exception as exc:  # noqa: BLE001 - keep polling after network errors
                logger.warning("getUpdates failed: %s", type(exc).__name__)
                time.sleep(2)
                continue
            for update in updates:
                update_id = update.get("update_id")
                if update_id is not None:
                    offset = int(update_id) + 1
                try:
                    self.handle_update(update)
                except Exception:
                    logger.exception("Failed to handle Telegram update")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    if not settings.telegram_bot_token:
        print("TELEGRAM_BOT_TOKEN is not set in .env. Bot cannot start.")
        return 1
    if not settings.telegram_allowed_chat_ids:
        print("TELEGRAM_ALLOWED_CHAT_IDS is empty. Add your chat ID to .env; the bot stays private.")
        return 1
    repository = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repository)
    bot = TelegramBot(TelegramApi(settings.telegram_bot_token), service, repository, settings)
    bot.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
