#!/usr/bin/env python3
"""EALPR Stage 1: dataset audit, leakage-safe splits, and training data prep.

Follows 05_ACCURACY_AND_OVERFITTING.md:
- Split before augmentation.
- Group all data (vehicles, plate crops, character crops) by source plate id.
- Merge near-duplicate images into the same split group.
- Keep external test data separate and locked (never part of the split).
- No raw dataset files are modified.

Usage:
    python scripts/audit_and_split.py --dataset-root /path/to/EALPR-master \
        --out-dir /path/to/work [--seed 42] [--val-fraction 0.2]
    python scripts/audit_and_split.py --dataset-root ... --out-dir ... \
        --splits-from reports/stage1_audit/splits/plate_splits.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is present in Colab
    np = None

SPLIT_SEED = 42
VAL_FRACTION = 0.2
DHASH_MAX_DISTANCE = 6
RARE_CLASS_MIN_SAMPLES = 10
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
REQUIRED_CHAR_CLASSES = 27


def norm_name(name: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in name.lower()).split())


def locate_layout(root: Path) -> dict[str, Path | None]:
    """Find dataset sub-folders by name, tolerant to spelling and spacing."""
    layout: dict[str, Path | None] = {
        "vehicles": None,
        "vehicle_labels": None,
        "plates": None,
        "chars": None,
        "char_labels": None,
    }
    def has_direct_images(path: Path) -> bool:
        return any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in path.iterdir()
        )

    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        n = norm_name(path.name)
        if "labeling" in n:
            if "vehic" in n and layout["vehicle_labels"] is None:
                layout["vehicle_labels"] = path
            elif "character" in n and layout["char_labels"] is None:
                layout["char_labels"] = path
        elif has_direct_images(path):
            if "vehic" in n and layout["vehicles"] is None:
                layout["vehicles"] = path
            elif "character" in n and layout["chars"] is None:
                layout["chars"] = path
            elif "plates" in n and layout["plates"] is None:
                layout["plates"] = path
    return layout


def normalize_symbol(s: str) -> str:
    s = unicodedata.normalize("NFC", s.strip())
    return s.replace("\ufe0f", "").replace("\u200f", "").replace("\u200e", "")


def read_classes(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    classes = [normalize_symbol(l) for l in lines if l.strip()]
    return classes


def plate_id_from_name(name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    return stem.split("_", 1)[0]


def parse_label_file(path: Path):
    """Return (boxes, errors). boxes: list of (cls, cx, cy, w, h)."""
    boxes, errors = [], []
    text = path.read_text(encoding="utf-8", errors="replace")
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{i} expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            errors.append(f"{path.name}:{i} non-numeric value")
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            errors.append(f"{path.name}:{i} value outside 0..1")
            continue
        if w <= 0 or h <= 0:
            errors.append(f"{path.name}:{i} zero or negative box size")
            continue
        if cx - w / 2 < -0.02 or cy - h / 2 < -0.02 or cx + w / 2 > 1.02 or cy + h / 2 > 1.02:
            errors.append(f"{path.name}:{i} box extends outside image")
            continue
        boxes.append((cls, cx, cy, w, h))
    return boxes, errors


def validate_label_file(path: Path, n_classes: int):
    """Return (valid_lines, error_count, error_messages)."""
    valid, errors = [], []
    text = path.read_text(encoding="utf-8", errors="replace")
    raw_lines = [l.strip() for l in text.splitlines() if l.strip()]
    for i, line in enumerate(raw_lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{i} expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            errors.append(f"{path.name}:{i} non-numeric value")
            continue
        if not 0 <= cls < n_classes:
            errors.append(f"{path.name}:{i} class id {cls} out of range 0..{n_classes - 1}")
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            errors.append(f"{path.name}:{i} value outside 0..1")
            continue
        if w <= 0 or h <= 0:
            errors.append(f"{path.name}:{i} zero or negative box size")
            continue
        if cx - w / 2 < -0.02 or cy - h / 2 < -0.02 or cx + w / 2 > 1.02 or cy + h / 2 > 1.02:
            errors.append(f"{path.name}:{i} box extends outside image")
            continue
        valid.append((cls, cx, cy, w, h))
    return valid, errors


def dhash(path: Path) -> int | None:
    """64-bit difference hash of an image greyscale thumbnail."""
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(im.getdata())
    except (OSError, ValueError):
        return None
    value = 0
    for row in range(8):
        for col in range(8):
            left = pixels[row * 9 + col]
            right = pixels[row * 9 + col + 1]
            value = (value << 1) | (1 if left > right else 0)
    return value


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def similar_pairs(hashes: dict[Path, int], max_distance: int) -> list[tuple[Path, Path, int]]:
    """Find image pairs with Hamming distance <= max_distance on their dhash."""
    items = [(p, h) for p, h in hashes.items() if h is not None]
    pairs: list[tuple[Path, Path, int]] = []
    if np is not None:
        arr = np.array([h for _, h in items], dtype=np.uint64)
        popcount = np.array([(i).bit_count() for i in range(256)], dtype=np.uint8)
        n = len(items)
        chunk = 512
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            xor = arr[start:end, None] ^ arr[None, :]
            bytes_view = xor.view(np.uint8).reshape(end - start, n, 8)
            dist = popcount[bytes_view].sum(axis=2)
            for i_local, i in enumerate(range(start, end)):
                js = np.where(dist[i_local] <= max_distance)[0]
                for j in js:
                    if j > i:
                        pairs.append((items[i][0], items[int(j)][0], int(dist[i_local, j])))
    else:  # pragma: no cover - fallback without numpy
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = (items[i][1] ^ items[j][1]).bit_count()
                if d <= max_distance:
                    pairs.append((items[i][0], items[j][0], d))
    return pairs


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            return im.size
    except (OSError, ValueError):
        return None


def resize_stats(paths: list[Path], sample_limit: int = 400) -> dict:
    widths, heights = [], []
    step = max(1, len(paths) // sample_limit)
    for p in paths[::step][:sample_limit]:
        size = image_size(p)
        if size is not None:
            widths.append(size[0])
            heights.append(size[1])
    if not widths:
        return {"sampled": 0}
    widths.sort()
    heights.sort()

    def q(v, f):
        return v[min(len(v) - 1, int(f * (len(v) - 1)))]

    return {
        "sampled": len(widths),
        "width_min": widths[0],
        "width_median": q(widths, 0.5),
        "width_max": widths[-1],
        "height_min": heights[0],
        "height_median": q(heights, 0.5),
        "height_max": heights[-1],
    }


def build_audit(layout: dict[str, Path | None], dataset_root: Path) -> dict:
    errors: list[str] = []
    for key in ("vehicles", "vehicle_labels", "plates", "chars", "char_labels"):
        if layout[key] is None:
            errors.append(f"Missing dataset folder for '{key}' under {dataset_root}")
    if errors:
        raise SystemExit("Cannot locate dataset layout:\n  " + "\n  ".join(errors))

    vehicles_dir = layout["vehicles"]
    vehicle_labels_dir = layout["vehicle_labels"]
    plates_dir = layout["plates"]
    chars_dir = layout["chars"]
    char_labels_dir = layout["char_labels"]

    audit: dict = {"dataset_root": str(dataset_root), "folders": {k: v.name for k, v in layout.items()}}

    # ---- classes ----
    vehicle_classes_file = vehicle_labels_dir / "classes.txt"
    char_classes_file = char_labels_dir / "classes.txt"
    vehicle_classes = read_classes(vehicle_classes_file) if vehicle_classes_file.exists() else ["license_plate"]
    char_classes = read_classes(char_classes_file) if char_classes_file.exists() else []
    audit["vehicle_classes"] = vehicle_classes
    audit["char_classes"] = char_classes
    if len(char_classes) != REQUIRED_CHAR_CLASSES:
        audit.setdefault("issues", []).append(
            f"char classes.txt has {len(char_classes)} classes, expected {REQUIRED_CHAR_CLASSES}"
        )

    # ---- vehicles images ----
    vehicle_images = sorted(p for p in vehicles_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    vehicles_by_id: dict[str, list[Path]] = defaultdict(list)
    for p in vehicle_images:
        vehicles_by_id[plate_id_from_name(p.name)].append(p)

    # ---- vehicle labels ----
    vehicle_label_files = sorted(
        p for p in vehicle_labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt" and p.name != "classes.txt"
    )
    v_labels: dict[str, list[tuple]] = {}
    v_errors: list[str] = []
    v_empty_files = 0
    v_multi_box = 0
    for p in vehicle_label_files:
        pid = plate_id_from_name(p.name)
        boxes, errs = validate_label_file(p, max(1, len(vehicle_classes)))
        v_errors.extend(errs)
        if not boxes and not errs:
            v_empty_files += 1
        if len(boxes) > 1:
            v_multi_box += 1
        if boxes:
            v_labels[pid] = boxes

    v_label_ids = {plate_id_from_name(p.name) for p in vehicle_label_files}
    audit["vehicles"] = {
        "image_count": len(vehicle_images),
        "label_file_count": len(vehicle_label_files),
        "images_with_valid_label": len(v_labels),
        "label_boxes_total": sum(len(b) for b in v_labels.values()),
        "label_files_with_multiple_boxes": v_multi_box,
        "empty_label_files": v_empty_files,
        "invalid_label_lines": len(v_errors),
        "invalid_label_examples": v_errors[:10],
        "images_without_label_file": sorted(set(vehicles_by_id) - v_label_ids),
        "label_files_without_image": sorted(v_label_ids - set(vehicles_by_id)),
        "image_size_stats": resize_stats(vehicle_images),
    }

    # ---- plate crops ----
    plate_images = sorted(p for p in plates_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    plates_by_id: dict[str, list[Path]] = defaultdict(list)
    for p in plate_images:
        plates_by_id[plate_id_from_name(p.name)].append(p)
    audit["plates"] = {
        "image_count": len(plate_images),
        "plate_ids": len(plates_by_id),
        "image_size_stats": resize_stats(plate_images),
    }

    # ---- character label files ----
    char_label_files = sorted(
        p for p in char_labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt" and p.name != "classes.txt"
    )
    c_labels: dict[str, list[tuple]] = {}
    c_errors: list[str] = []
    c_empty_files = 0
    char_class_counter: Counter = Counter()
    for p in char_label_files:
        pid = plate_id_from_name(p.name)
        boxes, errs = validate_label_file(p, max(1, len(char_classes)))
        c_errors.extend(errs)
        if not boxes and not errs:
            c_empty_files += 1
        if boxes:
            c_labels[pid] = boxes
            for b in boxes:
                char_class_counter[b[0]] += 1
    c_label_ids = {plate_id_from_name(p.name) for p in char_label_files}
    audit["character_labels"] = {
        "label_file_count": len(char_label_files),
        "plates_with_valid_char_boxes": len(c_labels),
        "boxes_total": sum(len(b) for b in c_labels.values()),
        "empty_label_files": c_empty_files,
        "invalid_label_lines": len(c_errors),
        "invalid_label_examples": c_errors[:10],
        "label_files_without_plate_crop": sorted(c_label_ids - set(plates_by_id)),
        "plate_crops_without_label_file": sorted(set(plates_by_id) - c_label_ids),
        "boxes_per_class_index": {str(k): v for k, v in sorted(char_class_counter.items())},
    }

    # ---- character crops ----
    char_crop_files = sorted(p for p in chars_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    crops_by_class: Counter = Counter()
    crops_by_plate: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    unknown_symbols: Counter = Counter()
    unparsable_names: list[str] = []
    char_class_set = set(char_classes)
    for p in char_crop_files:
        stem = p.stem
        parts = stem.rsplit("-", 2)
        if len(parts) != 3:
            unparsable_names.append(p.name)
            continue
        plate_part, symbol, _idx = parts
        pid = plate_id_from_name(plate_part)
        symbol = normalize_symbol(symbol)
        if symbol not in char_class_set:
            unknown_symbols[symbol] += 1
            continue
        crops_by_class[symbol] += 1
        crops_by_plate[pid].append((p, symbol))

    audit["character_crops"] = {
        "crop_count": len(char_crop_files),
        "parsed_crops": sum(crops_by_class.values()),
        "unparsable_filenames": len(unparsable_names),
        "unknown_symbol_crops": dict(unknown_symbols),
        "count_by_class": {c: crops_by_class.get(c, 0) for c in char_classes},
        "plate_ids": len(crops_by_plate),
        "image_size_stats": resize_stats([p for p in char_crop_files[:2000]]),
        "crops_without_plate_crop": sorted(set(crops_by_plate) - set(plates_by_id)),
    }

    # ---- plate id universe ----
    all_ids = set(vehicles_by_id) | set(plates_by_id) | set(crops_by_plate)
    audit["plate_ids"] = {
        "total": len(all_ids),
        "in_vehicles": len(vehicles_by_id),
        "in_plate_crops": len(plates_by_id),
        "in_char_labels": len(c_labels),
        "in_char_crops": len(crops_by_plate),
        "char_labels_without_crop": sorted(set(c_labels) - set(crops_by_plate)),
        "crop_without_char_labels": sorted(set(crops_by_plate) - set(c_labels)),
    }

    audit["issues"] = audit.get("issues", [])
    return audit, {
        "vehicles_by_id": vehicles_by_id,
        "v_labels": v_labels,
        "plates_by_id": plates_by_id,
        "c_labels": c_labels,
        "crops_by_plate": crops_by_plate,
        "crops_by_class": crops_by_class,
        "char_classes": char_classes,
        "vehicle_classes": vehicle_classes,
    }


def make_duplicate_groups(data: dict, audit: dict) -> tuple[UnionFind, dict]:
    uf = UnionFind()
    all_ids = set(data["vehicles_by_id"]) | set(data["plates_by_id"])
    for pid in all_ids:
        uf.find(pid)

    info = {"hashed_images": 0, "unreadable_images": 0, "exact_duplicate_pairs": 0, "near_duplicate_pairs": 0}

    # exact duplicates by md5
    md5_map: dict[str, list[Path]] = defaultdict(list)
    all_images: list[Path] = []
    for pid in all_ids:
        all_images.extend(data["vehicles_by_id"].get(pid, []))
        all_images.extend(data["plates_by_id"].get(pid, []))
    for p in all_images:
        md5_map[md5_file(p)].append(p)
    for paths in md5_map.values():
        if len(paths) > 1:
            info["exact_duplicate_pairs"] += len(paths) - 1
            base = plate_id_from_name(paths[0].name)
            for p in paths[1:]:
                uf.union(base, plate_id_from_name(p.name))

    # near duplicates by dhash
    hashes: dict[Path, int] = {}
    for p in all_images:
        h = dhash(p)
        if h is None:
            info["unreadable_images"] += 1
        else:
            hashes[p] = h
    info["hashed_images"] = len(hashes)
    pairs = similar_pairs(hashes, DHASH_MAX_DISTANCE)
    for a, b, _d in pairs:
        pid_a = plate_id_from_name(a.name)
        pid_b = plate_id_from_name(b.name)
        if pid_a != pid_b:
            info["near_duplicate_pairs"] += 1
            uf.union(pid_a, pid_b)
    return uf, info


def assign_splits(
    all_ids: set[str],
    uf: UnionFind,
    data: dict,
    seed: int,
    val_fraction: float,
) -> dict:
    # groups: root plate id -> member ids
    groups: dict[str, list[str]] = defaultdict(list)
    for pid in all_ids:
        groups[uf.find(pid)].append(pid)
    for root, members in groups.items():
        members.sort()

    # rare classes: plates containing any class with few crops are forced into train
    class_counts: Counter = Counter()
    for pid, items in data["crops_by_plate"].items():
        for _p, sym in items:
            class_counts[sym] += 1
    rare_classes = {c for c, n in class_counts.items() if 0 < n < RARE_CLASS_MIN_SAMPLES}
    rare_plates = {
        pid
        for pid, items in data["crops_by_plate"].items()
        if any(sym in rare_classes for _p, sym in items)
    }
    forced_train_roots = {uf.find(pid) for pid in rare_plates}

    roots = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(roots)
    total = len(all_ids)
    target_val = max(1, round(total * val_fraction))
    split_of_root: dict[str, str] = {}
    val_count = 0
    for root in roots:
        if root in forced_train_roots:
            split_of_root[root] = "train"
            continue
        members = len(groups[root])
        if val_count + members <= target_val or val_count == 0:
            split_of_root[root] = "val"
            val_count += members
        else:
            split_of_root[root] = "train"

    plate_split: dict[str, str] = {}
    group_of: dict[str, str] = {}
    sorted_roots = sorted(groups)
    root_to_gid = {root: f"g{i + 1:04d}" for i, root in enumerate(sorted_roots)}
    for root, members in groups.items():
        for pid in members:
            plate_split[pid] = split_of_root[root]
            group_of[pid] = root_to_gid[root]

    meta = {
        "seed": seed,
        "val_fraction_target": val_fraction,
        "group_count": len(groups),
        "rare_classes_forced_train": sorted(rare_classes),
        "rare_plates_forced_train": sorted(rare_plates),
        "train_plates": sum(1 for s in plate_split.values() if s == "train"),
        "val_plates": sum(1 for s in plate_split.values() if s == "val"),
        "multi_member_groups": sum(1 for m in groups.values() if len(m) > 1),
    }
    return {"plate_split": plate_split, "group_of": group_of, "groups": groups, "meta": meta}


def write_char_classes_json(out_dir: Path, char_classes: list[str]) -> Path:
    path = out_dir / "char_classes" / "ealpr_char_classes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": char_classes,
        "index": {c: i for i, c in enumerate(char_classes)},
        "count": len(char_classes),
        "source": "EALPR- LP characters dataset/Characters Labeling/classes.txt",
        "normalization": "NFC",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_or_compute_splits(args, data: dict, audit: dict):
    if args.splits_from:
        mapping: dict[str, str] = {}
        group_of: dict[str, str] = {}
        with open(args.splits_from, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                mapping[row["plate_id"]] = row["split"]
                group_of[row["plate_id"]] = row["group_id"]
        all_ids = set(data["vehicles_by_id"]) | set(data["plates_by_id"]) | set(data["crops_by_plate"])
        meta = {
            "source": str(args.splits_from),
            "train_plates": sum(1 for v in mapping.values() if v == "train"),
            "val_plates": sum(1 for v in mapping.values() if v == "val"),
        }
        if not all_ids <= set(mapping):
            missing = len(all_ids - set(mapping))
            meta["warning"] = f"{missing} plate ids in dataset are not in the split file"
        return {"plate_split": mapping, "group_of": group_of, "meta": meta}

    all_ids = set(data["vehicles_by_id"]) | set(data["plates_by_id"]) | set(data["crops_by_plate"])
    uf, dup_info = make_duplicate_groups(data, audit)
    audit["duplicates"] = dup_info
    result = assign_splits(all_ids, uf, data, args.seed, args.val_fraction)
    result["meta"]["duplicate_scan"] = dup_info
    return result


def copy_file(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return True
    try:
        shutil.copy2(src, dst)
        return True
    except (OSError, shutil.Error):
        return False


def build_training_data(out_dir: Path, data: dict, splits: dict, char_classes: list[str]) -> dict:
    plate_split = splits["plate_split"]
    v_labels = data["v_labels"]
    c_labels = data["c_labels"]

    plate_root = out_dir / "yolo_plate"
    char_root = out_dir / "yolo_char"
    cls_root = out_dir / "classifier"
    # Class folders carry a zero-padded index prefix so Ultralytics/ImageFolder
    # (which sorts folder names lexicographically) keeps the classes.txt order.
    cls_dir_names = {c: f"{i:02d}_{c}" for i, c in enumerate(char_classes)}
    for d in (plate_root, char_root, cls_root):
        if d.exists():
            shutil.rmtree(d)

    stats = {
        "plate_detector": {"train": 0, "val": 0, "skipped_no_label": 0, "skipped_unreadable": 0},
        "char_detector": {"train": 0, "val": 0, "skipped_no_label": 0, "skipped_unreadable": 0},
        "classifier": {"train": 0, "val": 0, "skipped_unknown": 0, "skipped_unreadable": 0},
    }

    # 1) plate detector dataset
    for pid, images in data["vehicles_by_id"].items():
        split = plate_split.get(pid)
        if split not in ("train", "val"):
            continue
        boxes = v_labels.get(pid)
        if not boxes:
            stats["plate_detector"]["skipped_no_label"] += len(images)
            continue
        for img in images:
            stem = img.stem
            dst_img = plate_root / "images" / split / img.name
            dst_lbl = plate_root / "labels" / split / f"{stem}.txt"
            if not copy_file(img, dst_img):
                stats["plate_detector"]["skipped_unreadable"] += 1
                continue
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.write_text(
                "\n".join(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in boxes) + "\n",
                encoding="utf-8",
            )
            stats["plate_detector"][split] += 1

    # 2) character detector dataset (one class only: 0 = char)
    #    The 27 character classes belong only to the character classifier.
    for pid, plates in data["plates_by_id"].items():
        split = plate_split.get(pid)
        if split not in ("train", "val"):
            continue
        boxes = c_labels.get(pid)
        if not boxes:
            stats["char_detector"]["skipped_no_label"] += len(plates)
            continue
        for img in plates:
            stem = img.stem
            dst_img = char_root / "images" / split / img.name
            dst_lbl = char_root / "labels" / split / f"{stem}.txt"
            if not copy_file(img, dst_img):
                stats["char_detector"]["skipped_unreadable"] += 1
                continue
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            dst_lbl.write_text(
                "\n".join(f"0 {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in boxes) + "\n",
                encoding="utf-8",
            )
            stats["char_detector"][split] += 1

    # 3) character classifier dataset (folder per class)
    for pid, items in data["crops_by_plate"].items():
        split = plate_split.get(pid)
        if split not in ("train", "val"):
            continue
        for src, symbol in items:
            dst = cls_root / split / cls_dir_names[symbol] / src.name
            if not copy_file(src, dst):
                stats["classifier"]["skipped_unreadable"] += 1
                continue
            stats["classifier"][split] += 1

    # remove empty classifier train/val class folders so class list stays clean
    for split in ("train", "val"):
        split_dir = cls_root / split
        if split_dir.exists():
            for d in split_dir.iterdir():
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()

    # data yaml files
    plate_yaml = plate_root / "data.yaml"
    plate_yaml.write_text(
        f"path: {plate_root.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"nc: 1\nnames:\n  0: license_plate\n",
        encoding="utf-8",
    )
    # character detector: exactly one class (char). The 27 classes are for the classifier only.
    char_yaml = char_root / "data.yaml"
    char_yaml.write_text(
        f"path: {char_root.as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 1\nnames:\n  0: char\n",
        encoding="utf-8",
    )

    return {
        "stats": stats,
        "yaml_paths": {"plate": str(plate_yaml), "char": str(char_yaml)},
        "classifier_dir": str(cls_root),
    }


def write_reports(out_dir: Path, audit: dict, splits: dict, build: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(exist_ok=True)

    report = {
        "audit": audit,
        "splits": splits["meta"],
        "training_data": build["stats"],
        "yaml_paths": build["yaml_paths"],
        "classifier_dir": build["classifier_dir"],
    }
    (out_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plate_split = splits["plate_split"]
    group_of = splits.get("group_of", {})
    with open(splits_dir / "plate_splits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["plate_id", "split", "group_id"])
        for pid in sorted(plate_split):
            w.writerow([pid, plate_split[pid], group_of.get(pid, "")])

    # markdown summary
    v = audit["vehicles"]
    p = audit["plates"]
    cl = audit["character_labels"]
    cc = audit["character_crops"]
    lines = [
        "# EALPR Stage 1 — Dataset Audit and Split Report",
        "",
        "Generated from actual files by `scripts/audit_and_split.py`.",
        "",
        f"Dataset root: `{audit['dataset_root']}`",
        "",
        "## Counts",
        f"- Vehicle images: {v['image_count']} (valid labels: {v['images_with_valid_label']}, boxes: {v['label_boxes_total']})",
        f"- Vehicle label files: {v['label_file_count']} (empty: {v['empty_label_files']}, invalid lines: {v['invalid_label_lines']}, multi-box files: {v['label_files_with_multiple_boxes']})",
        f"- Images without label file: {len(v['images_without_label_file'])}; label files without image: {len(v['label_files_without_image'])}",
        f"- Plate crops: {p['image_count']}",
        f"- Character label files: {cl['label_file_count']} (valid: {cl['plates_with_valid_char_boxes']}, boxes: {cl['boxes_total']}, empty: {cl['empty_label_files']}, invalid lines: {cl['invalid_label_lines']})",
        f"- Plate crops without character labels: {len(cl['plate_crops_without_label_file'])}",
        f"- Character crops: {cc['crop_count']} (parsed: {cc['parsed_crops']}, unparsable names: {cc['unparsable_filenames']}, unknown symbols: {sum(cc['unknown_symbol_crops'].values())})",
        f"- Total plate ids: {audit['plate_ids']['total']}",
        "",
        "## Character classes",
        f"- classes.txt count: {len(audit['char_classes'])}",
        "- Per-class crop counts:",
    ]
    for c in audit["char_classes"]:
        lines.append(f"  - `{c}`: {cc['count_by_class'].get(c, 0)}")
    if cc["unknown_symbol_crops"]:
        lines.append(f"- Unknown symbols in crop filenames: {cc['unknown_symbol_crops']}")
    lines += [
        "",
        "## Splits",
        f"- Seed: {splits['meta'].get('seed')}, val fraction target: {splits['meta'].get('val_fraction_target')}",
        f"- Groups: {splits['meta'].get('group_count')}, multi-member groups: {splits['meta'].get('multi_member_groups')}",
        f"- Train plate ids: {splits['meta'].get('train_plates')}, Val plate ids: {splits['meta'].get('val_plates')}",
        f"- Rare classes forced into train: {splits['meta'].get('rare_classes_forced_train')}",
        f"- Rare plates forced into train: {splits['meta'].get('rare_plates_forced_train')}",
    ]
    if "duplicate_scan" in splits["meta"]:
        d = splits["meta"]["duplicate_scan"]
        lines.append(
            f"- Duplicate scan: hashed {d['hashed_images']}, unreadable {d['unreadable_images']}, "
            f"exact-duplicate pairs {d['exact_duplicate_pairs']}, near-duplicate pairs {d['near_duplicate_pairs']} (dhash distance <= {DHASH_MAX_DISTANCE})"
        )
    lines += [
        "",
        "## Training data prepared",
        f"- Plate detector: {build['stats']['plate_detector']}",
        f"- Character detector: {build['stats']['char_detector']}",
        f"- Character classifier: {build['stats']['classifier']}",
        "",
        "## External test",
        "External test images are NOT part of this split. Collect them separately and register them in `external_test/external_test_registry.csv` with manually verified plate strings.",
        "",
        "## Issues",
    ]
    issues = audit.get("issues", [])
    if issues:
        lines += [f"- {i}" for i in issues]
    else:
        lines.append("- None recorded.")
    (out_dir / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # external test registry template
    ext_dir = out_dir / "external_test"
    ext_dir.mkdir(exist_ok=True)
    reg = ext_dir / "external_test_registry.csv"
    if not reg.exists():
        with open(reg, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image_path", "correct_plate", "verified_by", "verified_date", "source_note"])
    (ext_dir / "README.md").write_text(
        "# External Test Registry\n\n"
        "Put separately collected, unseen vehicle images here (outside the training dataset).\n"
        "Every image needs a manually verified `correct_plate` before evaluation.\n"
        "These images are locked: never train or tune on them.\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EALPR dataset audit and leakage-safe split")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--splits-from", default=None, help="Reuse an existing plate_splits.csv")
    parser.add_argument("--no-build", action="store_true", help="Audit and split only; do not copy images")
    args = parser.parse_args(argv)

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    layout = locate_layout(dataset_root)
    audit, data = build_audit(layout, dataset_root)
    char_classes = data["char_classes"]

    splits = load_or_compute_splits(args, data, audit)
    write_char_classes_json(out_dir, char_classes)

    if args.no_build:
        build = {
            "stats": {"note": "skipped by --no-build"},
            "yaml_paths": {},
            "classifier_dir": "",
        }
    else:
        build = build_training_data(out_dir, data, splits, char_classes)

    write_reports(out_dir, audit, splits, build)

    print("AUDIT_OK")
    print(f"vehicle_images={audit['vehicles']['image_count']} vehicle_labels={audit['vehicles']['label_file_count']}")
    print(f"plate_crops={audit['plates']['image_count']}")
    print(
        f"char_label_files={audit['character_labels']['label_file_count']} "
        f"char_boxes={audit['character_labels']['boxes_total']}"
    )
    print(f"char_crops={audit['character_crops']['crop_count']} char_classes={len(char_classes)}")
    print(f"plate_ids={audit['plate_ids']['total']}")
    print(f"train_plates={splits['meta'].get('train_plates')} val_plates={splits['meta'].get('val_plates')}")
    if not args.no_build:
        print(f"build={json.dumps(build['stats'], ensure_ascii=False)}")
    print(f"report={out_dir / 'audit_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
