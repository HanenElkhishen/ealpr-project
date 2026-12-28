"""Load and check the local model artifact bundle in ``models/``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ealpr.config import Settings
from ealpr.vision.character_classifier import (
    CharacterClassifier,
    ClassifierSetupError,
    YoloCharacterClassifier,
)
from ealpr.vision.detectors import CharacterDetector, ObjectDetector, PlateDetector


class ModelBundleError(RuntimeError):
    """Clear setup error when a required model artifact is missing or invalid."""


@dataclass
class ModelBundle:
    plate_detector: ObjectDetector
    character_detector: ObjectDetector
    character_classifier: CharacterClassifier
    classes: list[str]


def required_artifacts(settings: Settings) -> list[Path]:
    return [
        settings.model_file(settings.plate_detector_file),
        settings.model_file(settings.char_detector_file),
        settings.model_file(settings.char_classifier_file),
        settings.model_file(settings.char_classes_file),
    ]


def missing_artifacts(settings: Settings) -> list[str]:
    """Return the file names of missing required artifacts (empty list when complete)."""
    return [path.name for path in required_artifacts(settings) if not path.exists()]


def load_classes(settings: Settings) -> list[str]:
    path = settings.model_file(settings.char_classes_file)
    if not path.exists():
        raise ModelBundleError(
            f"Missing class mapping: {path}. Download ealpr_char_classes.json from Colab."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        classes = payload["classes"] if isinstance(payload, dict) else payload
    except (OSError, ValueError, KeyError) as exc:
        raise ModelBundleError(f"Invalid class mapping file: {path}") from exc
    if not isinstance(classes, list) or not classes:
        raise ModelBundleError(f"Class mapping has no classes: {path}")
    return [str(c) for c in classes]


def load_model_bundle(settings: Settings) -> ModelBundle:
    """Load the three YOLO models and the class mapping. Fail clearly if anything is missing."""
    missing = missing_artifacts(settings)
    if missing:
        raise ModelBundleError(
            "Missing required model file(s) in models/: "
            + ", ".join(missing)
            + ". Download the final artifacts from Colab and put them in models/."
        )
    classes = load_classes(settings)
    try:
        plate = PlateDetector(
            settings.model_file(settings.plate_detector_file),
            conf_threshold=settings.plate_conf_threshold,
        ).load()
        chars = CharacterDetector(
            settings.model_file(settings.char_detector_file),
            conf_threshold=settings.char_det_conf_threshold,
        ).load()
        classifier = YoloCharacterClassifier(
            settings.model_file(settings.char_classifier_file), classes
        ).load()
    except ClassifierSetupError as exc:
        raise ModelBundleError(str(exc)) from exc
    except Exception as exc:  # ultralytics load errors
        raise ModelBundleError(f"Could not load model artifacts: {exc}") from exc
    return ModelBundle(
        plate_detector=plate,
        character_detector=chars,
        character_classifier=classifier,
        classes=classes,
    )
