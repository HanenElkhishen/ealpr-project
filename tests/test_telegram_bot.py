"""Tests for the Telegram bot handlers with a fake Telegram API (no network)."""

from __future__ import annotations

from PIL import Image

from ealpr.config import Settings
from ealpr.data.repository import RecordRepository
from ealpr.integrations.telegram_bot import TelegramBot, encode_multipart
from ealpr.services.recognition_service import RecognitionService, resolve_stored_path
from ealpr.vision.detections import Box, CharacterResult, PipelineResult

ALLOWED_CHAT = 111
BLOCKED_CHAT = 999


class FakeTelegramApi:
    def __init__(self, downloads=None):
        self.downloads = downloads or {}
        self.download_calls = []
        self.messages = []
        self.photos = []

    def send_message(self, chat_id, text):
        self.messages.append((chat_id, text))

    def send_photo(self, chat_id, path, caption=None):
        self.photos.append((chat_id, str(path), caption))

    def download_file(self, file_id):
        self.download_calls.append(file_id)
        value = self.downloads[file_id]
        if isinstance(value, Exception):
            raise value
        return value


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def run(self, image):
        self.calls.append(image.size)
        if self.error:
            raise self.error
        return self.result


def success_result():
    return PipelineResult(
        status="success",
        plate_number="أب١",
        plate_bbox=Box(20, 30, 180, 70),
        plate_confidence=0.95,
        characters=[
            CharacterResult(0, "أ", 0.9, 0.85, Box(22, 33, 42, 58)),
            CharacterResult(1, "ب", 0.8, 0.85, Box(62, 33, 82, 58)),
            CharacterResult(2, "١", 0.7, 0.85, Box(102, 33, 122, 58)),
        ],
        warnings=[],
        plate_crop=Image.new("RGB", (176, 44), (1, 2, 3)),
        annotated_image=Image.new("RGB", (200, 100), (4, 5, 6)),
    )


def make_bot(settings: Settings, api: FakeTelegramApi, pipeline: FakePipeline):
    settings.telegram_allowed_chat_ids = frozenset({ALLOWED_CHAT})
    repo = RecordRepository(settings.database_path)
    service = RecognitionService(settings, repo, pipeline=pipeline)
    bot = TelegramBot(api, service, repo, settings)
    return bot, repo


def photo_update(chat_id=ALLOWED_CHAT, photos=None):
    if photos is None:
        photos = [{"file_id": "small", "width": 90, "height": 60, "file_size": 1000}]
    return {"update_id": 1, "message": {"chat": {"id": chat_id}, "photo": photos}}


def text_update(text, chat_id=ALLOWED_CHAT):
    return {"update_id": 2, "message": {"chat": {"id": chat_id}, "text": text}}


def test_photo_reads_with_shared_service_and_saves_telegram_source(settings, jpeg_bytes):
    api = FakeTelegramApi(downloads={"small": jpeg_bytes})
    pipeline = FakePipeline(result=success_result())
    bot, repo = make_bot(settings, api, pipeline)

    bot.handle_update(photo_update())

    assert api.download_calls == ["small"]
    assert len(pipeline.calls) == 1
    assert repo.count() == 1
    record = repo.list(limit=1)[0]
    assert record["source"] == "telegram"
    assert record["status"] == "success"
    assert record["plate_number"] == "أب١"
    assert len(api.messages) == 1
    chat_id, text = api.messages[0]
    assert chat_id == ALLOWED_CHAT
    assert "Plate: أب١" in text
    assert "Status: success" in text
    assert record["record_id"] in text
    assert len(api.photos) == 1
    assert resolve_stored_path(settings, api.photos[0][1]) is not None
    assert api.photos[0][0] == ALLOWED_CHAT


def test_photo_picks_largest_size(settings, jpeg_bytes):
    api = FakeTelegramApi(downloads={"small": jpeg_bytes, "big": jpeg_bytes})
    bot, repo = make_bot(settings, api, FakePipeline(result=success_result()))
    photos = [
        {"file_id": "small", "width": 90, "height": 60, "file_size": 1000},
        {"file_id": "big", "width": 800, "height": 600, "file_size": 9000},
    ]
    bot.handle_update(photo_update(photos=photos))
    assert api.download_calls == ["big"]
    assert repo.count() == 1


def test_blocked_chat_cannot_trigger_recognition(settings, jpeg_bytes):
    api = FakeTelegramApi(downloads={"small": jpeg_bytes})
    pipeline = FakePipeline(result=success_result())
    bot, repo = make_bot(settings, api, pipeline)
    bot.handle_update(photo_update(chat_id=BLOCKED_CHAT))
    assert api.download_calls == []
    assert pipeline.calls == []
    assert repo.count() == 0
    assert "private" in api.messages[0][1].lower()


def test_commands_start_last_stats(settings, jpeg_bytes):
    api = FakeTelegramApi(downloads={"small": jpeg_bytes})
    bot, _repo = make_bot(settings, api, FakePipeline(result=success_result()))

    bot.handle_update(text_update("/start"))
    assert "EALPR private bot" in api.messages[-1][1]

    bot.handle_update(text_update("/last"))
    assert "No records yet" in api.messages[-1][1]

    bot.handle_update(text_update("/stats"))
    assert "No recognition records yet" in api.messages[-1][1]

    bot.handle_update(photo_update())
    bot.handle_update(text_update("/last"))
    last_text = api.messages[-1][1]
    assert "أب١" in last_text and "telegram" in last_text

    bot.handle_update(text_update("/stats"))
    stats_text = api.messages[-1][1]
    assert "Total records: 1" in stats_text
    assert "Successful reads: 1 (100.0%)" in stats_text


def test_unknown_text_returns_help(settings):
    api = FakeTelegramApi()
    bot, _ = make_bot(settings, api, FakePipeline(result=success_result()))
    bot.handle_update(text_update("hello"))
    assert "Send one vehicle image" in api.messages[-1][1]


def test_document_message_returns_guidance(settings):
    api = FakeTelegramApi()
    bot, repo = make_bot(settings, api, FakePipeline(result=success_result()))
    update = {"update_id": 3, "message": {"chat": {"id": ALLOWED_CHAT}, "document": {"file_id": "x"}}}
    bot.handle_update(update)
    assert "Send one vehicle image as a photo" in api.messages[-1][1]
    assert repo.count() == 0


def test_download_failure_is_reported_without_crash(settings):
    api = FakeTelegramApi(downloads={"small": RuntimeError("telegram down")})
    pipeline = FakePipeline(result=success_result())
    bot, repo = make_bot(settings, api, pipeline)
    bot.handle_update(photo_update())
    assert pipeline.calls == []
    assert repo.count() == 0
    assert "Could not download" in api.messages[-1][1]


def test_pipeline_error_is_saved_and_reported(settings, jpeg_bytes):
    api = FakeTelegramApi(downloads={"small": jpeg_bytes})
    bot, repo = make_bot(settings, api, FakePipeline(error=RuntimeError("boom")))
    bot.handle_update(photo_update())
    assert repo.count() == 1
    record = repo.list(limit=1)[0]
    assert record["status"] == "error"
    assert record["source"] == "telegram"
    text = api.messages[-1][1]
    assert "Status: error" in text
    assert "boom" in text


def test_encode_multipart_contains_fields_and_file():
    body, content_type = encode_multipart(
        {"chat_id": 111, "caption": "hi"}, {"photo": ("a.jpg", b"JPEGDATA", "image/jpeg")}
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    assert b'name="chat_id"' in body
    assert b'filename="a.jpg"' in body
    assert b"JPEGDATA" in body
