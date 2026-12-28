"""Image upload validation and safe decoding (EXIF orientation corrected)."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from ealpr.config import Settings

ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an upload is rejected; the message is safe to show to the user."""


@dataclass(frozen=True)
class ValidatedImage:
    image: Image.Image
    width: int
    height: int
    sha256: str
    original_filename: str


def validate_image_bytes(
    data: bytes,
    filename: str,
    settings: Settings,
) -> ValidatedImage:
    """Check type, size, and readability. Return an RGB image with EXIF orientation applied."""
    name = (filename or "upload").replace("\\", "/").split("/")[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise ImageValidationError(f"Unsupported file type '.{ext}'. Allowed: {allowed}.")
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageValidationError(f"The file is larger than {limit_mb:.0f} MB.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.format not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{probe.format}'. Allowed: JPG, JPEG, PNG, WebP."
                )
            probe.verify()
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            image = img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("The file is not a readable image.") from exc

    return ValidatedImage(
        image=image,
        width=image.width,
        height=image.height,
        sha256=hashlib.sha256(data).hexdigest(),
        original_filename=name,
    )


def validate_image_path(path: Path, settings: Settings) -> ValidatedImage:
    """Validate an image file on disk (used by tests and scripts)."""
    path = Path(path)
    return validate_image_bytes(path.read_bytes(), path.name, settings)
