"""YOLO object detectors (plate detector and character detector).

The Ultralytics import happens only inside ``load()`` so tests can run with fake models
and without torch installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from PIL import Image

from ealpr.vision.detections import Box, Detection


class ObjectDetector(Protocol):
    """Interface used by the pipeline for plate and character detection."""

    def detect(self, image: Image.Image) -> list[Detection]: ...


class YoloDetector:
    """Thin adapter around an Ultralytics YOLO detection model."""

    def __init__(self, weights_path: Path, conf_threshold: float = 0.25):
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self._model = None

    def load(self) -> YoloDetector:
        from ultralytics import YOLO

        self._model = YOLO(str(self.weights_path))
        return self

    def detect(self, image: Image.Image) -> list[Detection]:
        if self._model is None:
            self.load()
        results = self._model.predict(
            source=image,
            conf=self.conf_threshold,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            xyxy = boxes.xyxy.cpu().numpy().tolist()
            confs = boxes.conf.cpu().numpy().tolist()
            classes = boxes.cls.cpu().numpy().tolist() if boxes.cls is not None else [0] * len(xyxy)
            for coords, conf, cls_id in zip(xyxy, confs, classes):
                cls_int = int(cls_id)
                label = names.get(cls_int, str(cls_int)) if isinstance(names, dict) else str(cls_int)
                detections.append(
                    Detection(box=Box.from_xyxy(coords), confidence=float(conf), label=str(label))
                )
        return detections


class PlateDetector(YoloDetector):
    """Plate detector: one class (license_plate)."""


class CharacterDetector(YoloDetector):
    """Character detector: one class (char); it finds character boxes only."""
