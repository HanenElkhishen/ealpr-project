"""Tests for scripts/colab_helpers.py and the notebook text contracts."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_helpers():
    spec = importlib.util.spec_from_file_location("colab_helpers_test", ROOT / "scripts" / "colab_helpers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_dataset_root(base: Path) -> Path:
    root = base / "ealpr-master"
    (root / "EALPR Vechicles dataset").mkdir(parents=True)
    (root / "EALPR- Plates dataset").mkdir(parents=True)
    (root / "EALPR- LP characters dataset").mkdir(parents=True)
    return root


def test_download_dataset_kagglehub_success_returns_without_secrets(tmp_path, monkeypatch):
    ch = load_helpers()
    dataset = make_dataset_root(tmp_path / "kaggle_cache")

    calls = {"n": 0}
    fake = types.ModuleType("kagglehub")

    def dataset_download(name):
        calls["n"] += 1
        assert name == "mahmoudgafar22/ealpr-master"
        return str(dataset)

    fake.dataset_download = dataset_download
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.setattr(ch, "DATASET_DIR", tmp_path / "no_cached_dataset")
    # kg secrets / colab must not be touched after a successful kagglehub download
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.colab", None)

    def boom(*_a, **_k):
        raise AssertionError("subprocess must not run after a successful kagglehub download")

    monkeypatch.setattr(ch.subprocess, "run", boom)

    root = ch.download_dataset()
    assert Path(root) == dataset
    assert calls["n"] == 1


def test_download_dataset_kagglehub_success_returns_path_even_without_known_layout(tmp_path, monkeypatch):
    ch = load_helpers()
    dataset = tmp_path / "kaggle_cache" / "versions" / "1"
    dataset.mkdir(parents=True)

    fake = types.ModuleType("kagglehub")
    fake.dataset_download = lambda name: str(dataset)
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.setattr(ch, "DATASET_DIR", tmp_path / "no_cached_dataset")
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.colab", None)
    monkeypatch.setattr(
        ch.subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("subprocess must not run")),
    )

    root = ch.download_dataset()
    assert Path(root) == dataset


def test_assert_classifier_classes_accepts_exact_order():
    ch = load_helpers()
    ch.assert_classifier_classes({0: "أ", 1: "ب", 2: "١"}, ["أ", "ب", "١"])
    ch.assert_classifier_classes({"0": "أ", "1": "ب", "2": "١"}, ["أ", "ب", "١"])


def test_assert_classifier_classes_rejects_wrong_order_or_count():
    ch = load_helpers()
    with pytest.raises(AssertionError):
        ch.assert_classifier_classes({0: "ب", 1: "أ"}, ["أ", "ب"])
    with pytest.raises(AssertionError):
        ch.assert_classifier_classes({0: "أ"}, ["أ", "ب"])
    with pytest.raises(AssertionError):
        ch.assert_classifier_classes({0: "أ", 1: "ب"}, ["أ", "ج"])


def test_assert_classifier_classes_accepts_index_prefixed_folders():
    ch = load_helpers()
    ch.assert_classifier_classes({0: "00_أ", 1: "01_ب", 2: "18_١"}, ["أ", "ب", "١"])
    with pytest.raises(AssertionError):
        ch.assert_classifier_classes({0: "01_ب", 1: "00_أ"}, ["أ", "ب"])


def test_index_prefixed_classifier_folders_sort_in_json_order():
    ch = load_helpers()
    classes = json.loads(
        (ROOT / "reports" / "stage1_audit" / "char_classes" / "ealpr_char_classes.json").read_text(
            encoding="utf-8"
        )
    )["classes"]
    assert len(classes) == 27
    dirs = [f"{i:02d}_{c}" for i, c in enumerate(classes)]
    assert sorted(dirs) == dirs, "lexicographic folder sort must equal ealpr_char_classes.json order"
    ch.assert_classifier_classes(dict(enumerate(dirs)), classes)


def test_count_epochs_reads_results_csv_rows(tmp_path):
    ch = load_helpers()
    csv = tmp_path / "results.csv"
    csv.write_text("epoch,metric\n1,0.5\n2,0.7\n3,0.8\n", encoding="utf-8")
    assert ch.count_epochs(csv) == 3
    assert ch.count_epochs(tmp_path / "missing.csv") is None


def test_notebooks_count_epochs_from_results_csv():
    for name in (
        "02_train_plate_detector.ipynb",
        "03_train_char_detector.ipynb",
        "04_train_char_classifier.ipynb",
    ):
        src = _notebook_source(name)
        assert 'ch.count_epochs(RUN / "results.csv")' in src, name
        assert "len(results.curves)" not in src, name


def _notebook_source(name: str) -> str:
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"])


def _notebook_markdown(name: str) -> str:
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")


def test_notebook01_packs_yaml_with_distinct_names():
    src = _notebook_source("01_dataset_audit_and_splits.ipynb")
    assert '"plate_data.yaml"' in src
    assert '"char_data.yaml"' in src
    assert 'STAGE1 / "yamls" / Path(name).name' not in src


def test_notebook03_says_char_detector_has_one_class():
    text = _notebook_markdown("03_train_char_detector.ipynb") + _notebook_source("03_train_char_detector.ipynb")
    assert "character detector (27 character classes)" not in text
    assert "one class only: char" in text
    assert "1 class: char" in text
    assert "yolo_char" in text


def test_notebook04_asserts_classifier_class_order():
    src = _notebook_source("04_train_char_classifier.ipynb")
    assert "ch.assert_classifier_classes(check.names, expected_classes)" in src
    assert 'ealpr_char_classes.json' in src
    assert "imgsz=160" in src
