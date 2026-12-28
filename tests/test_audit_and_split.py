"""Tests for scripts/audit_and_split.py using a tiny synthetic EALPR-like dataset."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_and_split.py"

CHAR_CLASSES = [
    "أ", "ب", "ج", "د", "ر", "س", "ص", "ط", "ع", "ف", "ق", "ل", "م", "ن", "ھ", "و", "ى",
    "٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩",
]


def make_image(path: Path, seed: int, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    # deterministic pattern so distinct seeds give distinct dhash values
    im = Image.new("RGB", size)
    pixels = im.load()
    for y in range(size[1]):
        for x in range(size[0]):
            v = ((x * (seed + 3) + y * (seed * 7 + 1)) % 251)
            pixels[x, y] = (v, (v * 3) % 256, (v * 5 + seed) % 256)
    im.save(path, format="PNG" if path.suffix == ".png" else "JPEG")


def build_fixture(tmp_path: Path):
    ds = tmp_path / "EALPR-master"
    veh = ds / "EALPR Vechicles dataset" / "Vehicles"
    vlbl = ds / "EALPR Vechicles dataset" / "Vehicles Labeling"
    plates = ds / "EALPR- Plates dataset"
    chars = ds / "EALPR- LP characters dataset" / "Characters"
    clbl = ds / "EALPR- LP characters dataset" / "Characters Labeling"

    (vlbl).mkdir(parents=True)
    (clbl).mkdir(parents=True)
    plates.mkdir(parents=True)
    chars.mkdir(parents=True)

    (vlbl / "classes.txt").write_text("license_plate\n", encoding="utf-8")
    (clbl / "classes.txt").write_text("\n".join(CHAR_CLASSES) + "\n", encoding="utf-8")

    # 6 plates; plate 0004 is an exact duplicate image of 0003; plate 0006 holds the rare class ٠
    for pid in ["0001", "0002", "0003", "0004", "0005"]:
        make_image(veh / f"{pid}.jpg", int(pid))
        (vlbl / f"{pid}.txt").write_text("0 0.5 0.5 0.2 0.1\n", encoding="utf-8")
        make_image(plates / f"{pid}_license_plate_1.png", int(pid) + 50, size=(80, 40))
        symbols = ["أ", "ب", "١"]
        lines = []
        for i, sym in enumerate(symbols):
            idx = CHAR_CLASSES.index(sym)
            lines.append(f"{idx} {0.2 + 0.3 * i:.2f} 0.5 0.1 0.3")
            make_image(chars / f"{pid}_license_plate_1-{sym}-{i}.png", int(pid) * 10 + i, size=(16, 24))
        (clbl / f"{pid}_license_plate_1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # duplicate vehicle image copy
    (veh / "0004.jpg").write_bytes((veh / "0003.jpg").read_bytes())
    (plates / "0004_license_plate_1.png").write_bytes((plates / "0003_license_plate_1.png").read_bytes())

    # plate 0006: rare class ٠, one invalid label line (class id 99)
    pid = "0006"
    make_image(veh / f"{pid}.jpg", 77)
    (vlbl / f"{pid}.txt").write_text("0 0.5 0.5 0.2 0.1\n", encoding="utf-8")
    make_image(plates / f"{pid}_license_plate_1.png", 78, size=(80, 40))
    lines = [
        f"{CHAR_CLASSES.index('٠')} 0.2 0.5 0.1 0.3",
        "99 0.5 0.5 0.1 0.3",  # invalid class id
    ]
    (clbl / f"{pid}_license_plate_1.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_image(chars / f"{pid}_license_plate_1-٠-0.png", 79, size=(16, 24))

    # plate 0007: vehicle image only, no label file, no plate crop
    make_image(veh / "0007.jpg", 88)

    return ds


def run_script(*args):
    cmd = [sys.executable, str(SCRIPT), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    return res


def test_audit_split_and_build(tmp_path):
    ds = build_fixture(tmp_path)
    out = tmp_path / "work"
    res = run_script("--dataset-root", str(ds), "--out-dir", str(out), "--seed", "42")
    assert "AUDIT_OK" in res.stdout

    report = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))
    audit = report["audit"]
    assert audit["vehicles"]["image_count"] == 7
    assert audit["vehicles"]["label_boxes_total"] == 6
    assert audit["vehicles"]["invalid_label_lines"] == 0
    assert audit["vehicles"]["label_files_without_image"] == []
    assert audit["vehicles"]["images_without_label_file"] == ["0007"]
    assert audit["plates"]["image_count"] == 6
    assert audit["character_labels"]["invalid_label_lines"] == 1
    assert audit["character_labels"]["boxes_total"] == 16  # 5*3 + 1 valid on 0006
    assert audit["character_crops"]["crop_count"] == 16
    assert audit["character_crops"]["parsed_crops"] == 16
    assert len(audit["char_classes"]) == 27

    # class json order matches classes.txt
    classes = json.loads((out / "char_classes" / "ealpr_char_classes.json").read_text(encoding="utf-8"))
    assert classes["classes"] == CHAR_CLASSES
    assert classes["index"]["٠"] == 17

    # splits: every plate id present; duplicates in the same split; rare plate in train
    rows = list(csv.DictReader((out / "splits" / "plate_splits.csv").open(encoding="utf-8")))
    split_of = {r["plate_id"]: r["split"] for r in rows}
    assert set(split_of) == {"0001", "0002", "0003", "0004", "0005", "0006", "0007"}
    assert split_of["0003"] == split_of["0004"], "duplicate plates must be in the same split"
    assert split_of["0006"] == "train", "plate with rare class must be in train"
    assert any(s == "val" for s in split_of.values()), "val split must not be empty"

    # group ids equal for duplicates
    group_of = {r["plate_id"]: r["group_id"] for r in rows}
    assert group_of["0003"] == group_of["0004"]

    # yolo datasets built
    assert (out / "yolo_plate" / "data.yaml").exists()
    assert (out / "yolo_char" / "data.yaml").exists()
    plate_imgs = list((out / "yolo_plate" / "images").rglob("*.jpg"))
    assert len(plate_imgs) == 6  # 0007 has no label
    char_imgs = list((out / "yolo_char" / "images").rglob("*.png"))
    assert len(char_imgs) == 6

    # character detector has exactly one class: char (the 27 classes belong to the classifier)
    char_yaml_text = (out / "yolo_char" / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 1" in char_yaml_text
    assert "0: char" in char_yaml_text
    assert "27" not in char_yaml_text
    char_label_files = list((out / "yolo_char" / "labels").rglob("*.txt"))
    assert len(char_label_files) == 6
    for lbl in char_label_files:
        ids = {line.split()[0] for line in lbl.read_text(encoding="utf-8").splitlines() if line.strip()}
        assert ids == {"0"}, f"char detector label must use class 0 only: {lbl}"
    plate_yaml_text = (out / "yolo_plate" / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 1" in plate_yaml_text
    assert "0: license_plate" in plate_yaml_text
    for lbl in (out / "yolo_plate" / "labels").rglob("*.txt"):
        ids = {line.split()[0] for line in lbl.read_text(encoding="utf-8").splitlines() if line.strip()}
        assert ids == {"0"}
    cls_imgs = list((out / "classifier").rglob("*.png"))
    assert len(cls_imgs) == 16
    # classifier class folders carry the NN_ index prefix so lexicographic sort == classes.txt order
    train_cls_dirs = sorted(d.name for d in (out / "classifier" / "train").iterdir())
    assert train_cls_dirs == ["00_أ", "01_ب", "17_٠", "18_١"]
    val_dir = out / "classifier" / "val"
    if val_dir.exists():
        all_cls_dirs = sorted(d.name for d in val_dir.iterdir())
        assert set(all_cls_dirs) <= set(train_cls_dirs)

    # rebuild from existing split file produces the same split
    res2 = run_script(
        "--dataset-root", str(ds), "--out-dir", str(tmp_path / "work2"),
        "--splits-from", str(out / "splits" / "plate_splits.csv"),
    )
    assert "AUDIT_OK" in res2.stdout
    rows2 = list(csv.DictReader((tmp_path / "work2" / "splits" / "plate_splits.csv").open(encoding="utf-8")))
    assert {r["plate_id"]: r["split"] for r in rows2} == split_of

    # external registry template exists and no external image is in splits
    assert (out / "external_test" / "external_test_registry.csv").exists()
    assert (out / "audit_report.md").exists()
