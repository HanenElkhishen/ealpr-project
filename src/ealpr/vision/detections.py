"""Shared data types for the recognition pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates of the image it belongs to."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(self.x2 - self.x1, 0.0)

    @property
    def height(self) -> float:
        return max(self.y2 - self.y1, 0.0)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    def to_list(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]

    @classmethod
    def from_xyxy(cls, values) -> Box:
        x1, y1, x2, y2 = (float(v) for v in values)
        return cls(x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    """One detected object box with its model confidence."""

    box: Box
    confidence: float
    label: str = ""


@dataclass(frozen=True)
class CharacterResult:
    """One recognised character, with its box in the original image coordinates."""

    position: int
    character: str
    confidence: float
    detection_confidence: float
    box: Box

    def to_dict(self) -> dict:
        return {
            "position": self.position,
            "character": self.character,
            "confidence": round(self.confidence, 4),
            "detection_confidence": round(self.detection_confidence, 4),
            "bbox": self.box.to_list(),
        }


@dataclass
class PipelineResult:
    """Structured result of one image through the three-model pipeline."""

    status: str  # success | no_plate | low_confidence
    plate_number: str | None = None
    plate_bbox: Box | None = None
    plate_confidence: float | None = None
    characters: list[CharacterResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    plate_crop: Image.Image | None = None
    annotated_image: Image.Image | None = None
    # Per project decision, no calibrated overall formula exists yet.
    overall_confidence: float | None = None
