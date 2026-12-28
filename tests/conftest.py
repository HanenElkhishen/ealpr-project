"""Shared pytest fixtures for Gate D tests (fake models; no network)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ealpr.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        project_root=tmp_path,
        models_dir=tmp_path / "models",
        database_path=tmp_path / "database" / "ealpr.db",
        images_dir=tmp_path / "data" / "app_images",
    )


def make_image_bytes(size=(200, 100), color=(120, 130, 140), fmt="JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def jpeg_bytes():
    return make_image_bytes()
