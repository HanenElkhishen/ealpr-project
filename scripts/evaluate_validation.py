"""Real validation evaluation for the EALPR pipeline (Gate C/D verification).

Runs the real YOLO models on the locked validation split and measures:
1. End-to-end pipeline exact-match on vehicle images.
2. Character detector recall and box quality on ground-truth plate crops.
3. Character classifier accuracy on ground-truth character crops.
4. Threshold sensitivity and error categories.

Ground-truth reading order ("egyptian"): letters (right block) read right-to-left,
then Arabic-Indic digits (left block) read left-to-right.

Usage:
    python scripts/evaluate_validation.py --dataset-root <EALPR-master> --out <report.json>
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ealpr.config import Settings
from ealpr.vision.character_classifier import YoloCharacterClassifier
from ealpr.vision.detections import Box
from ealpr.vision.detectors import CharacterDetector, PlateDetector
from ealpr.vision.pipeline import RecognitionPipeline, expand_box, iou

DIGITS = set("٠١٢٣٤٥٦٧٨٩0123456789")
PLATE_CONF_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
CHAR_CONF_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


def read_label_file(path: Path, n_classes: int) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not path.exists():
        return rows
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if not 0 <= cls < n_classes or not all(0 <= v <= 1 for v in (cx, cy, w, h)):
            continue
        rows.append((cls, cx, cy, w, h))
    return rows


def gt_string(rows, classes: list[str]) -> str:
    n_letters = 17
    letters = sorted(((cx, c) for c, cx, _, _, _ in rows if c < n_letters), reverse=True)
    digits = sorted((cx, c) for c, cx, _, _, _ in rows if c >= n_letters)
    return "".join(classes[c] for _, c in letters + digits)


def gt_string_ltr(rows, classes: list[str]) -> str:
    return "".join(classes[c] for _, c in sorted((cx, c) for c, cx, _, _, _ in rows))


def order_predicted(chars: list[dict], mode: str) -> str:
    """Reorder pipeline characters by their absolute box center x."""
    def cx(item: dict) -> float:
        box = item["bbox"]
        return (box[0] + box[2]) / 2.0

    if mode == "ltr":
        return "".join(c["character"] for c in sorted(chars, key=cx))
    if mode == "rtl":
        return "".join(c["character"] for c in sorted(chars, key=cx, reverse=True))
    letters = sorted((c for c in chars if c["character"] not in DIGITS), key=cx, reverse=True)
    digits = sorted((c for c in chars if c["character"] in DIGITS), key=cx)
    return "".join(c["character"] for c in letters + digits)


def box_iou_xywh(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def norm_to_xyxy(cx, cy, w, h, size) -> tuple[float, float, float, float]:
    W, H = size
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def match_boxes(pred_xyxy: list, gt_xyxy: list, iou_thr: float = 0.5):
    """Greedy IoU matching. Returns (matches[(pi, gi, iou)], unmatched_pred, unmatched_gt)."""
    pairs = []
    for pi, p in enumerate(pred_xyxy):
        for gi, g in enumerate(gt_xyxy):
            v = box_iou_xywh(p, g)
            if v >= iou_thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for v, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi, v))
    return matches, [i for i in range(len(pred_xyxy)) if i not in used_p], [
        i for i in range(len(gt_xyxy)) if i not in used_g
    ]


def classify_error(gt: str, pred: str) -> str:
    if pred == gt:
        return "correct"
    matcher = difflib.SequenceMatcher(a=gt, b=pred)
    ops = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    kinds = {op[0] for op in ops}
    if kinds == {"delete"}:
        return "missed_char"
    if kinds == {"insert"}:
        return "extra_char"
    if kinds == {"replace"}:
        if sorted(gt) == sorted(pred):
            return "wrong_order"
        return "wrong_classification"
    return "mixed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--splits", default=str(ROOT / "reports/stage1_audit/splits/plate_splits.csv"))
    parser.add_argument("--out", default=str(ROOT / "reports/validation_eval/validation_eval.json"))
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N images (0 = all)")
    args = parser.parse_args(argv)

    dataset_root = Path(args.dataset_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()

    classes = json.loads((settings.models_dir / settings.char_classes_file).read_text(encoding="utf-8"))["classes"]
    with open(args.splits, newline="", encoding="utf-8") as fh:
        val_ids = {row["plate_id"] for row in csv.DictReader(fh) if row["split"] == "val"}

    vehicles_dir = dataset_root / "EALPR Vechicles dataset" / "Vehicles"
    vehicle_labels = dataset_root / "EALPR Vechicles dataset" / "Vehicles Labeling"
    plates_dir = dataset_root / "EALPR- Plates dataset"
    char_labels_dir = dataset_root / "EALPR- LP characters dataset" / "Characters Labeling"

    # ---- collect validation samples ----
    samples = []
    excluded = Counter()
    for pid in sorted(val_ids):
        v_label = vehicle_labels / f"{pid}.txt"
        v_rows = read_label_file(v_label, 1)
        if not v_rows:
            excluded["no_vehicle_label"] += 1
            continue
        image_path = vehicles_dir / f"{pid}.jpg"
        if not image_path.exists():
            excluded["no_image"] += 1
            continue
        char_files = sorted(
            p for p in char_labels_dir.glob(f"{pid}_license_plate_*.txt") if p.name != "classes.txt"
        )
        char_rows = []
        char_stem = None
        for p in sorted(char_files, key=lambda p: p.stat().st_size, reverse=True):
            rows = read_label_file(p, len(classes))
            if rows:
                char_rows = rows
                char_stem = p.stem
                break
        if not char_rows:
            excluded["no_char_labels"] += 1
            continue
        if len(v_rows) != 1:
            excluded["multi_box_vehicle"] += 1
            continue
        plate_crop_path = plates_dir / f"{char_stem}.png"
        samples.append(
            {
                "plate_id": pid,
                "image_path": image_path,
                "plate_box_norm": v_rows[0],
                "char_rows": char_rows,
                "char_stem": char_stem,
                "plate_crop_path": plate_crop_path,
            }
        )
    if args.limit:
        samples = samples[: args.limit]
    print(f"val_ids={len(val_ids)} evaluable={len(samples)} excluded={dict(excluded)}", flush=True)

    # ---- load models ----
    t0 = time.perf_counter()
    plate_model = PlateDetector(
        settings.model_file(settings.plate_detector_file),
        conf_threshold=settings.plate_conf_threshold,
    ).load()
    char_model = CharacterDetector(
        settings.model_file(settings.char_detector_file),
        conf_threshold=settings.char_det_conf_threshold,
    ).load()
    classifier = YoloCharacterClassifier(
        settings.model_file(settings.char_classifier_file), classes
    ).load()
    pipeline = RecognitionPipeline(plate_model, char_model, classifier, settings)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    pipeline_rows = []
    char_det_rows = []
    classifier_rows = []
    unreadable = []

    for index, sample in enumerate(samples, start=1):
        pid = sample["plate_id"]
        gt = gt_string(sample["char_rows"], classes)
        gt_ltr = gt_string_ltr(sample["char_rows"], classes)
        # ---- 1) full pipeline on the vehicle image ----
        try:
            image = Image.open(sample["image_path"]).convert("RGB")
        except OSError:
            unreadable.append(pid)
            print(f"unreadable image skipped: {pid}", flush=True)
            continue
        start = time.perf_counter()
        result = pipeline.run(image)
        ms = int((time.perf_counter() - start) * 1000)
        plate_iou = None
        if result.plate_bbox is not None:
            gx1, gy1, gx2, gy2 = norm_to_xyxy(*sample["plate_box_norm"][1:], image.size)
            plate_iou = round(iou(result.plate_bbox, Box(gx1, gy1, gx2, gy2)), 4)
        pred_egyptian = order_predicted([c.to_dict() for c in result.characters], "egyptian")
        pred_ltr = order_predicted([c.to_dict() for c in result.characters], "ltr")
        error_type = classify_error(gt, pred_egyptian)
        if error_type != "correct":
            if result.status == "no_plate" or result.plate_bbox is None:
                error_type = "plate_not_detected"
            elif plate_iou is not None and plate_iou < 0.5:
                error_type = "plate_box_poor"
            elif not result.characters:
                error_type = "no_chars_detected"
        pipeline_rows.append(
            {
                "plate_id": pid,
                "gt": gt,
                "gt_ltr": gt_ltr,
                "pred_egyptian": pred_egyptian,
                "pred_ltr": pred_ltr,
                "status": result.status,
                "error_type": error_type,
                "warnings": result.warnings,
                "plate_confidence": round(result.plate_confidence, 4) if result.plate_confidence else None,
                "plate_iou": plate_iou,
                "char_confidences": [round(c.confidence, 4) for c in result.characters],
                "processing_ms": ms,
            }
        )

        # ---- 1b) plate detection at low conf for threshold curve ----
        # Reuse saved plate detections if available in an extra pass? Do a direct low-conf pass.
        low = plate_model._model.predict(source=image, conf=0.05, verbose=False)
        low_plates = []
        for res in low:
            if res.boxes is None:
                continue
            for xyxy, conf in zip(
                res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()
            ):
                low_plates.append((xyxy, float(conf)))
        gx1, gy1, gx2, gy2 = norm_to_xyxy(*sample["plate_box_norm"][1:], image.size)
        plate_gt_box = (gx1, gy1, gx2, gy2)
        best_at = {}
        for thr in PLATE_CONF_THRESHOLDS:
            kept = [p for p in low_plates if p[1] >= thr]
            hit = any(box_iou_xywh(p[0], plate_gt_box) >= 0.5 for p in kept)
            best_at[str(thr)] = hit
        pipeline_rows[-1]["plate_det_hit_by_threshold"] = best_at
        pipeline_rows[-1]["plate_best_low_conf_iou"] = round(
            max((box_iou_xywh(p[0], plate_gt_box) for p in low_plates), default=0.0), 4
        )

        # ---- 2) character detector + classifier on the ground-truth plate crop ----
        if sample["plate_crop_path"].exists():
            try:
                crop = Image.open(sample["plate_crop_path"]).convert("RGB")
            except OSError:
                print(f"unreadable plate crop skipped: {pid}", flush=True)
                continue
            raw = char_model._model.predict(source=crop, conf=0.05, verbose=False)
            dets = []
            for res in raw:
                if res.boxes is None:
                    continue
                for xyxy, conf in zip(
                    res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy().tolist()
                ):
                    dets.append((xyxy, float(conf)))
            gt_boxes = [norm_to_xyxy(cx, cy, w, h, crop.size) for _, cx, cy, w, h in sample["char_rows"]]
            # match detections at 0.25 (after dedup) with gt boxes
            det_kept_025 = [(b, c) for b, c in dets if c >= 0.25]
            # dedup keeps highest-confidence box when IoU >= 0.5
            det_kept_025.sort(key=lambda t: t[1], reverse=True)
            deduped = []
            for b, c in det_kept_025:
                if any(box_iou_xywh(b, d[0]) >= 0.5 for d in deduped):
                    continue
                deduped.append((b, c))
            matches, unmatched_pred, unmatched_gt = match_boxes(
                [b for b, _ in deduped], gt_boxes, 0.5
            )
            ious = [m[2] for m in matches]
            det_recall = len(matches) / len(gt_boxes) if gt_boxes else 0.0
            hit_by_thr = {}
            for thr in CHAR_CONF_THRESHOLDS:
                kept = [b for b, c in dets if c >= thr]
                mm, _, _ = match_boxes(kept, gt_boxes, 0.5)
                hit_by_thr[str(thr)] = round(len(mm) / len(gt_boxes), 4) if gt_boxes else 0.0
            char_det_rows.append(
                {
                    "plate_id": pid,
                    "gt_count": len(gt_boxes),
                    "det_count_conf025": len(deduped),
                    "recall_conf025": round(det_recall, 4),
                    "matched": len(matches),
                    "missing_gt_boxes": len(unmatched_gt),
                    "duplicate_detections": len(det_kept_025) - len(deduped),
                    "unmatched_pred": len(unmatched_pred),
                    "median_iou": round(statistics.median(ious), 4) if ious else None,
                    "mean_iou": round(statistics.mean(ious), 4) if ious else None,
                    "frac_iou_ge_075": round(sum(1 for v in ious if v >= 0.75) / len(ious), 4) if ious else None,
                    "frac_iou_ge_050": round(sum(1 for v in ious if v >= 0.5) / len(ious), 4) if ious else None,
                    "recall_by_conf": hit_by_thr,
                    "missing_gt_present_at_low_conf": None,
                }
            )
            # was a missed gt box found at low confidence (0.05..0.25)?
            missing_boxes = [gt_boxes[i] for i in unmatched_gt]
            found_low = 0
            for mb in missing_boxes:
                if any(box_iou_xywh(b, mb) >= 0.5 for b, c in dets if c < 0.25):
                    found_low += 1
            char_det_rows[-1]["missing_gt_present_at_low_conf"] = found_low
            # ---- 3) classifier on ground-truth char boxes (5% margin) ----
            for (cls, cx, cy, w, h), box in zip(sample["char_rows"], gt_boxes):
                x1, y1, x2, y2 = expand_box(Box(*box), settings.crop_margin, crop.size)
                char_crop = crop.crop((x1, y1, x2, y2))
                pred_cls, conf = classifier.classify(char_crop)
                classifier_rows.append(
                    {
                        "plate_id": pid,
                        "gt": classes[cls],
                        "pred": pred_cls,
                        "correct": pred_cls == classes[cls],
                        "confidence": round(conf, 4),
                    }
                )

        if index % 25 == 0 or index == len(samples):
            print(f"progress {index}/{len(samples)} elapsed={time.perf_counter() - t0:.0f}s", flush=True)
            _write_partial(out_path, pipeline_rows, char_det_rows, classifier_rows, samples, excluded)

    # ---- aggregate ----
    n = len(pipeline_rows)
    exact = sum(1 for r in pipeline_rows if r["pred_egyptian"] == r["gt"])
    exact_ltr = sum(1 for r in pipeline_rows if r["pred_ltr"] == r["gt_ltr"])
    error_counts = Counter(r["error_type"] for r in pipeline_rows)
    status_counts = Counter(r["status"] for r in pipeline_rows)

    det_rows = char_det_rows
    det_summary = {}
    if det_rows:
        gt_total = sum(r["gt_count"] for r in det_rows)
        matched = sum(r["matched"] for r in det_rows)
        all_ious = [r["median_iou"] for r in det_rows if r["median_iou"] is not None]
        det_summary = {
            "gt_char_boxes": gt_total,
            "matched_conf025": matched,
            "box_recall_conf025": round(matched / gt_total, 4) if gt_total else None,
            "plates_with_all_boxes_found": sum(1 for r in det_rows if r["missing_gt_boxes"] == 0),
            "plates": len(det_rows),
            "missing_gt_boxes_total": sum(r["missing_gt_boxes"] for r in det_rows),
            "missing_gt_present_at_low_conf": sum(r["missing_gt_present_at_low_conf"] for r in det_rows),
            "duplicate_detections_total": sum(r["duplicate_detections"] for r in det_rows),
            "unmatched_pred_total": sum(r["unmatched_pred"] for r in det_rows),
            "box_iou_median_across_plates": round(statistics.median(all_ious), 4) if all_ious else None,
            "recall_by_conf": {
                str(t): round(
                    statistics.mean(r["recall_by_conf"][str(t)] for r in det_rows), 4
                )
                for t in CHAR_CONF_THRESHOLDS
            },
        }

    cls_summary = {}
    if classifier_rows:
        total = len(classifier_rows)
        correct = sum(1 for r in classifier_rows if r["correct"])
        wrong = [r for r in classifier_rows if not r["correct"]]
        cls_summary = {
            "gt_char_crops": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else None,
            "wrong_examples": wrong[:15],
        }

    plate_recall_by_conf = {}
    for t in PLATE_CONF_THRESHOLDS:
        hits = sum(1 for r in pipeline_rows if r.get("plate_det_hit_by_threshold", {}).get(str(t)))
        plate_recall_by_conf[str(t)] = round(hits / n, 4) if n else None

    excluded["unreadable_image"] = len(unreadable)

    report = {
        "dataset_val_evaluable": n,
        "excluded": dict(excluded),
        "unreadable_plate_ids": unreadable,
        "pipeline": {
            "exact_match_egyptian_order": exact,
            "exact_match_rate_egyptian_order": round(exact / n, 4) if n else None,
            "exact_match_ltr_order": exact_ltr,
            "exact_match_rate_ltr_order": round(exact_ltr / n, 4) if n else None,
            "status_counts": dict(status_counts),
            "error_counts": dict(error_counts),
            "plate_detection_recall_by_conf": plate_recall_by_conf,
            "mean_processing_ms": round(statistics.mean(r["processing_ms"] for r in pipeline_rows), 1)
            if pipeline_rows
            else None,
            "low_confidence_chars": sum(
                1 for r in pipeline_rows for c in r["char_confidences"] if c < 0.5
            ),
            "total_chars": sum(len(r["char_confidences"]) for r in pipeline_rows),
        },
        "char_detector_on_gt_crops": det_summary,
        "classifier_on_gt_char_crops": cls_summary,
        "failures": [
            {
                "plate_id": r["plate_id"],
                "gt": r["gt"],
                "pred": r["pred_egyptian"],
                "error_type": r["error_type"],
                "status": r["status"],
                "plate_iou": r["plate_iou"],
                "warnings": r["warnings"],
            }
            for r in pipeline_rows
            if r["error_type"] != "correct"
        ],
        "samples": {
            "pipeline": pipeline_rows,
            "char_detector": char_det_rows,
            "classifier": classifier_rows,
        },
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("REPORT:", out_path)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("samples", "failures")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _write_partial(out_path, pipeline_rows, char_det_rows, classifier_rows, samples, excluded):
    out_path.write_text(
        json.dumps(
            {
                "progress": len(pipeline_rows),
                "total": len(samples),
                "excluded": dict(excluded),
                "samples": {
                    "pipeline": pipeline_rows,
                    "char_detector": char_det_rows,
                    "classifier": classifier_rows,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
