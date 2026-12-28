"""Tests for the recognition pipeline using fake detectors and a fake classifier."""

from __future__ import annotations

from PIL import Image

from ealpr.vision.detections import Box, Detection
from ealpr.vision.pipeline import RecognitionPipeline, deduplicate, expand_box


class FakeDetector:
    def __init__(self, detections):
        self.detections = list(detections)
        self.calls = []

    def detect(self, image):
        self.calls.append(image.size)
        return list(self.detections)


class FakeClassifier:
    def __init__(self, results):
        self.results = list(results)
        self.crops = []

    def classify(self, crop):
        self.crops.append(crop.size)
        return self.results.pop(0)


def det(x1, y1, x2, y2, conf=0.9):
    return Detection(box=Box(x1, y1, x2, y2), confidence=conf)


def make_pipeline(plate_dets, char_dets, labels, settings):
    plate = FakeDetector(plate_dets)
    chars = FakeDetector(char_dets)
    classifier = FakeClassifier(labels)
    pipeline = RecognitionPipeline(plate, chars, classifier, settings)
    return pipeline, plate, chars, classifier


IMAGE = Image.new("RGB", (200, 100), (50, 60, 70))
PLATE = det(20, 30, 180, 70, 0.95)
CHAR_BOXES = [det(10, 5, 30, 30, 0.9), det(50, 5, 70, 30, 0.85), det(90, 5, 110, 30, 0.8)]
LABELS = [("أ", 0.9), ("ب", 0.8), ("١", 0.7)]


def test_success_reads_plate_and_characters(settings):
    pipeline, plate, chars, classifier = make_pipeline([PLATE], CHAR_BOXES, LABELS, settings)
    result = pipeline.run(IMAGE)

    assert result.status == "success"
    # boxes left to right: أ ب ١ -> egyptian order: letters right-to-left (ب أ), then digit ١
    assert result.plate_number == "بأ١"
    assert result.overall_confidence is None
    assert result.warnings == []
    assert result.plate_bbox == PLATE.box
    assert result.plate_confidence == 0.95
    assert len(result.characters) == 3
    assert [c.character for c in result.characters] == ["ب", "أ", "١"]
    assert [c.position for c in result.characters] == [0, 1, 2]
    # plate box (20,30,180,70) with 5% margin -> crop (12,28,188,72)
    assert plate.calls == [IMAGE.size]
    assert chars.calls == [(176, 44)]
    assert classifier.crops == [(22, 27), (22, 27), (22, 27)]
    # character box mapped back to original image coordinates (ب is the middle box)
    assert result.characters[0].box.to_list() == [62.0, 33.0, 82.0, 58.0]
    assert result.plate_crop is not None and result.plate_crop.size == (176, 44)
    assert result.annotated_image is not None and result.annotated_image.size == IMAGE.size


def test_egyptian_order_default_reads_letters_first_then_digits(settings):
    # left to right: digit ١, digit ٢, letter أ, letter ب
    boxes = [
        det(10, 5, 30, 30, 0.9),
        det(40, 5, 60, 30, 0.9),
        det(90, 5, 110, 30, 0.9),
        det(120, 5, 140, 30, 0.9),
    ]
    labels = [("١", 0.9), ("٢", 0.9), ("أ", 0.9), ("ب", 0.9)]
    pipeline, _, _, _ = make_pipeline([PLATE], boxes, labels, settings)
    result = pipeline.run(IMAGE)
    # letters right-to-left (ب then أ), then digits left-to-right (١ then ٢)
    assert result.plate_number == "بأ١٢"
    assert [c.position for c in result.characters] == [0, 1, 2, 3]


def test_characters_are_ordered_left_to_right(settings):
    settings.char_order = "left_to_right"
    unordered = [CHAR_BOXES[2], CHAR_BOXES[0], CHAR_BOXES[1]]
    pipeline, _, _, _ = make_pipeline([PLATE], unordered, LABELS, settings)
    result = pipeline.run(IMAGE)
    assert result.plate_number == "أب١"


def test_right_to_left_order_is_configurable(settings):
    settings.char_order = "right_to_left"
    pipeline, _, _, _ = make_pipeline([PLATE], CHAR_BOXES, LABELS, settings)
    result = pipeline.run(IMAGE)
    assert result.plate_number == "١بأ"


def test_no_plate_returns_no_plate_status(settings):
    pipeline, _, _, _ = make_pipeline([], CHAR_BOXES, LABELS, settings)
    result = pipeline.run(IMAGE)
    assert result.status == "no_plate"
    assert result.plate_number is None
    assert result.characters == []
    assert result.plate_crop is None
    assert "no_plate_detected" in result.warnings


def test_plate_below_threshold_is_no_plate(settings):
    pipeline, _, chars, _ = make_pipeline([det(20, 30, 180, 70, 0.1)], CHAR_BOXES, LABELS, settings)
    result = pipeline.run(IMAGE)
    assert result.status == "no_plate"
    assert chars.calls == []


def test_multiple_plates_selects_highest_confidence_with_warning(settings):
    weak = det(0, 0, 50, 20, 0.4)
    pipeline, _, _, _ = make_pipeline([weak, PLATE], CHAR_BOXES, LABELS, settings)
    result = pipeline.run(IMAGE)
    assert result.status == "success"
    assert result.plate_bbox == PLATE.box
    assert "multiple_plates_detected" in result.warnings


def test_no_characters_returns_low_confidence(settings):
    pipeline, _, _, _ = make_pipeline([PLATE], [], [], settings)
    result = pipeline.run(IMAGE)
    assert result.status == "low_confidence"
    assert result.plate_number is None
    assert "no_characters_detected" in result.warnings
    assert result.plate_crop is not None
    assert result.annotated_image is not None


def test_low_classifier_confidence_returns_low_confidence(settings):
    labels = [("أ", 0.95), ("ب", 0.95), ("١", 0.30)]
    pipeline, _, _, _ = make_pipeline([PLATE], CHAR_BOXES, labels, settings)
    result = pipeline.run(IMAGE)
    assert result.status == "low_confidence"
    assert result.plate_number == "بأ١"
    assert "low_character_confidence" in result.warnings


def test_duplicate_character_detections_are_removed(settings):
    duplicate = det(12, 6, 32, 31, 0.7)  # overlaps first character box strongly
    pipeline, _, _, classifier = make_pipeline(
        [PLATE], [*CHAR_BOXES, duplicate], LABELS, settings
    )
    result = pipeline.run(IMAGE)
    assert result.status == "success"
    assert "duplicate_character_detections_removed" in result.warnings
    assert len(result.characters) == 3
    assert len(classifier.crops) == 3


def test_expand_box_clamps_to_image():
    box = Box(2, 2, 30, 20)
    assert expand_box(box, 0.5, (40, 24)) == (0, 0, 40, 24)


def test_deduplicate_keeps_highest_confidence():
    high = Detection(Box(0, 0, 10, 10), 0.9)
    low = Detection(Box(1, 1, 11, 11), 0.5)
    kept, removed = deduplicate([low, high], 0.5)
    assert kept == [high]
    assert removed is True
