"""Shared end-to-end recognition pipeline: plate -> characters -> classifier -> text."""

from __future__ import annotations

from dataclasses import replace

from PIL import Image, ImageDraw

from ealpr.config import Settings
from ealpr.vision.character_classifier import CharacterClassifier
from ealpr.vision.detections import Box, CharacterResult, Detection, PipelineResult
from ealpr.vision.detectors import ObjectDetector

_DIGITS = set("٠١٢٣٤٥٦٧٨٩0123456789")


def order_characters(characters: list[CharacterResult], mode: str) -> list[CharacterResult]:
    """Return characters in reading order with positions 0..n-1.

    "egyptian" reads letters right-to-left (right block), then digits left-to-right.
    "left_to_right" and "right_to_left" sort every character by box center x.
    """
    if mode == "right_to_left":
        ordered = sorted(characters, key=lambda c: -c.box.center_x)
    elif mode == "egyptian":
        letters = sorted(
            (c for c in characters if c.character not in _DIGITS),
            key=lambda c: -c.box.center_x,
        )
        digits = sorted(
            (c for c in characters if c.character in _DIGITS),
            key=lambda c: c.box.center_x,
        )
        ordered = letters + digits
    else:
        ordered = sorted(characters, key=lambda c: c.box.center_x)
    return [replace(item, position=index) for index, item in enumerate(ordered)]


def expand_box(box: Box, margin: float, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Grow a box by a fraction of its width/height and clamp it to the image."""
    img_w, img_h = image_size
    mx = box.width * margin
    my = box.height * margin
    x1 = max(round(box.x1 - mx), 0)
    y1 = max(round(box.y1 - my), 0)
    x2 = min(round(box.x2 + mx), img_w)
    y2 = min(round(box.y2 + my), img_h)
    if x2 <= x1:
        x2 = min(x1 + 1, img_w)
    if y2 <= y1:
        y2 = min(y1 + 1, img_h)
    return x1, y1, x2, y2


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def deduplicate(detections: list[Detection], iou_threshold: float) -> tuple[list[Detection], bool]:
    """Keep the highest-confidence box when two boxes overlap strongly."""
    kept: list[Detection] = []
    removed = False
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if any(iou(det.box, other.box) >= iou_threshold for other in kept):
            removed = True
            continue
        kept.append(det)
    return kept, removed


def draw_annotations(
    image: Image.Image,
    plate_box: Box,
    characters: list[CharacterResult],
) -> Image.Image:
    """Draw the selected plate box (green) and character boxes (blue) on a copy."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    draw.rectangle(plate_box.to_list(), outline=(0, 200, 0), width=3)
    for item in characters:
        draw.rectangle(item.box.to_list(), outline=(0, 120, 255), width=2)
    return annotated


class RecognitionPipeline:
    """Orchestrates the three models. Models are passed in, so tests can use fakes."""

    def __init__(
        self,
        plate_detector: ObjectDetector,
        character_detector: ObjectDetector,
        character_classifier: CharacterClassifier,
        settings: Settings,
    ):
        self.plate_detector = plate_detector
        self.character_detector = character_detector
        self.character_classifier = character_classifier
        self.settings = settings

    def run(self, image: Image.Image) -> PipelineResult:
        image = image.convert("RGB")
        warnings: list[str] = []

        plates = [
            det
            for det in self.plate_detector.detect(image)
            if det.confidence >= self.settings.plate_conf_threshold
        ]
        if not plates:
            return PipelineResult(status="no_plate", warnings=["no_plate_detected"])

        if len(plates) > 1:
            warnings.append("multiple_plates_detected")
        plate = max(plates, key=lambda det: det.confidence)
        plate_box = plate.box

        crop_coords = expand_box(plate_box, self.settings.crop_margin, image.size)
        plate_crop = image.crop(crop_coords)
        crop_origin_x, crop_origin_y = crop_coords[0], crop_coords[1]

        char_dets = [
            det
            for det in self.character_detector.detect(plate_crop)
            if det.confidence >= self.settings.char_det_conf_threshold
        ]
        char_dets, removed = deduplicate(char_dets, self.settings.char_dedup_iou)
        if removed:
            warnings.append("duplicate_character_detections_removed")

        if not char_dets:
            warnings.append("no_characters_detected")
            return PipelineResult(
                status="low_confidence",
                plate_number=None,
                plate_bbox=plate_box,
                plate_confidence=plate.confidence,
                characters=[],
                warnings=warnings,
                plate_crop=plate_crop,
                annotated_image=draw_annotations(image, plate_box, []),
            )

        # Classify crops from left to right so crop order is stable, then order the text.
        ordered = sorted(char_dets, key=lambda det: det.box.center_x)

        characters: list[CharacterResult] = []
        for position, det in enumerate(ordered):
            char_crop_coords = expand_box(det.box, self.settings.crop_margin, plate_crop.size)
            char_crop = plate_crop.crop(char_crop_coords)
            character, confidence = self.character_classifier.classify(char_crop)
            absolute_box = Box(
                det.box.x1 + crop_origin_x,
                det.box.y1 + crop_origin_y,
                det.box.x2 + crop_origin_x,
                det.box.y2 + crop_origin_y,
            )
            characters.append(
                CharacterResult(
                    position=position,
                    character=str(character),
                    confidence=float(confidence),
                    detection_confidence=float(det.confidence),
                    box=absolute_box,
                )
            )

        characters = order_characters(characters, self.settings.char_order)
        plate_number = "".join(item.character for item in characters)
        low_confidence = any(
            item.confidence < self.settings.char_cls_conf_threshold for item in characters
        )
        if low_confidence:
            warnings.append("low_character_confidence")
        if not self.settings.min_plate_chars <= len(characters) <= self.settings.max_plate_chars:
            warnings.append("unexpected_character_count")

        status = "low_confidence" if low_confidence else "success"
        annotated = draw_annotations(image, plate_box, characters)
        return PipelineResult(
            status=status,
            plate_number=plate_number,
            plate_bbox=plate_box,
            plate_confidence=float(plate.confidence),
            characters=characters,
            warnings=warnings,
            plate_crop=plate_crop,
            annotated_image=annotated,
            overall_confidence=None,
        )
