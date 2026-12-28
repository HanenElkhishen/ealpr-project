"""Character classifier interface and YOLOv8-cls adapter.

The pipeline depends only on the ``CharacterClassifier`` protocol. The YOLO adapter is
swapped in once ``models/ealpr_char_classifier_v1.pt`` is available.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from PIL import Image

_FOLDER_PREFIX = re.compile(r"^\d+_")


class ClassifierSetupError(RuntimeError):
    """Raised when the classifier weights are missing or their class order is wrong."""


class CharacterClassifier(Protocol):
    """Classify one cropped character image into one of the 27 supported classes."""

    def classify(self, crop: Image.Image) -> tuple[str, float]:
        """Return (character, confidence)."""
        ...


def _clean_names(model_names) -> list[str]:
    if isinstance(model_names, dict):
        raw = [model_names[k] for k in sorted(model_names, key=lambda k: int(k))]
    else:
        raw = list(model_names)
    return [_FOLDER_PREFIX.sub("", str(n), count=1) for n in raw]


class YoloCharacterClassifier:
    """Load ``ealpr_char_classifier_v1.pt`` and classify character crops."""

    def __init__(self, weights_path: Path, classes: list[str]):
        self.weights_path = Path(weights_path)
        self.classes = list(classes)
        self._model = None

    def load(self) -> YoloCharacterClassifier:
        if not self.weights_path.exists():
            raise ClassifierSetupError(
                f"Missing classifier weights: {self.weights_path}. "
                "Download ealpr_char_classifier_v1.pt from Colab and put it in models/."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment error path
            raise ClassifierSetupError(
                "ultralytics is not installed. Run: pip install -r requirements.txt"
            ) from exc
        model = YOLO(str(self.weights_path))
        got = _clean_names(model.names)
        if got != self.classes:
            raise ClassifierSetupError(
                "Classifier class order does not match ealpr_char_classes.json.\n"
                f"model.names: {got}\njson classes: {self.classes}"
            )
        self._model = model
        return self

    def classify(self, crop: Image.Image) -> tuple[str, float]:
        if self._model is None:
            self.load()
        results = self._model.predict(source=crop, verbose=False)
        probs = results[0].probs
        index = int(probs.top1)
        confidence = float(probs.top1conf)
        if not 0 <= index < len(self.classes):
            raise ClassifierSetupError(f"Classifier returned unknown class index {index}.")
        return self.classes[index], confidence
