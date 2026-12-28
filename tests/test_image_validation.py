"""Tests for image validation (type, size, readability, EXIF orientation)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from ealpr.utils.image_validation import (
    ImageValidationError,
    validate_image_bytes,
    validate_image_path,
)


def test_accepts_jpeg_png_webp_and_computes_hash(settings, jpeg_bytes):
    for fmt in ("JPEG", "PNG", "WEBP"):
        buffer = io.BytesIO()
        Image.new("RGB", (40, 30), (10, 20, 30)).save(buffer, format=fmt)
        result = validate_image_bytes(buffer.getvalue(), f"car.{fmt.lower()}", settings)
        assert result.width == 40 and result.height == 30
        assert len(result.sha256) == 64
    first = validate_image_bytes(jpeg_bytes, "car.jpg", settings)
    second = validate_image_bytes(jpeg_bytes, "car.jpeg", settings)
    assert first.sha256 == second.sha256


def test_filename_is_sanitized(settings, jpeg_bytes):
    result = validate_image_bytes(jpeg_bytes, "..\\evil/path/car.JPG", settings)
    assert result.original_filename == "car.JPG"


def test_rejects_unsupported_extension(settings, jpeg_bytes):
    with pytest.raises(ImageValidationError, match="Unsupported file type"):
        validate_image_bytes(jpeg_bytes, "notes.txt", settings)


def test_rejects_empty_file(settings):
    with pytest.raises(ImageValidationError, match="empty"):
        validate_image_bytes(b"", "car.jpg", settings)


def test_rejects_oversized_file(settings, jpeg_bytes):
    settings.max_upload_bytes = 10
    with pytest.raises(ImageValidationError, match="larger than"):
        validate_image_bytes(jpeg_bytes, "car.jpg", settings)


def test_rejects_unreadable_image(settings):
    with pytest.raises(ImageValidationError, match="not a readable image"):
        validate_image_bytes(b"not an image at all", "car.jpg", settings)


def test_applies_exif_orientation(settings):
    image = Image.new("RGB", (40, 20), (200, 100, 50))
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    result = validate_image_bytes(buffer.getvalue(), "rotated.jpg", settings)
    assert (result.width, result.height) == (20, 40)


def test_validate_image_path(settings, tmp_path, jpeg_bytes):
    path = tmp_path / "car.jpg"
    path.write_bytes(jpeg_bytes)
    result = validate_image_path(path, settings)
    assert result.original_filename == "car.jpg"
