"""Helpers shared by the EALPR Colab notebooks (GPU check, repo, dataset, rebuild)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_URL = "https://github.com/HanenElkhishen/ealpr-project.git"
PROJECT_DIR = Path("/content/ealpr-project")
WORK_DIR = Path("/content/ealpr_work")
DATASET_DIR = Path("/content/ealpr_dataset")
DRIVE_ZIP = Path("/content/drive/MyDrive/ealpr/ealpr-master.zip")
KAGGLE_DATASET = "mahmoudgafar22/ealpr-master"


def check_gpu(require_gpu: bool = True):
    """Print GPU info and verify CUDA. Raises if no GPU and require_gpu is True."""
    import shutil

    import torch

    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        print(out.stdout.strip() or out.stderr.strip())
    else:
        print("nvidia-smi not found: this runtime has no GPU.")
    ok = torch.cuda.is_available()
    print("torch", torch.__version__, "| cuda available:", ok)
    if require_gpu and not ok:
        raise RuntimeError(
            "No GPU found. In Colab click: Runtime > Change runtime type > T4 GPU > Save. "
            "Then run this cell again."
        )
    return torch.cuda.get_device_name(0) if ok else None


def ensure_repo(project_dir: Path = PROJECT_DIR) -> Path:
    """Clone the EALPR repo into /content (or pull the latest version) and chdir into it."""
    os.chdir("/content")
    if not project_dir.exists():
        subprocess.run(["git", "clone", REPO_URL, str(project_dir)], check=True)
    else:
        subprocess.run(["git", "-C", str(project_dir), "pull", "--ff-only"], check=False)
    os.chdir(project_dir)
    for p in (str(project_dir), str(project_dir / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    print("Repo ready:", project_dir)
    return project_dir


def _top_child_names(path: Path) -> list[str]:
    return [p.name.lower() for p in path.iterdir()] + [path.name.lower()]


def find_dataset_root(*roots) -> Path | None:
    """Find the directory whose direct children include the three EALPR sub-datasets."""
    for r in roots:
        if r is None:
            continue
        r = Path(r)
        if not r.exists():
            continue
        candidates = [r] + [p for p in sorted(r.rglob("*")) if p.is_dir()]
        for p in candidates:
            try:
                names = _top_child_names(p)
            except OSError:
                continue
            if (
                any("vehic" in n for n in names)
                and any("plates" in n for n in names)
                and any("character" in n for n in names)
            ):
                return p
    return None


def download_dataset(require_dataset: bool = True) -> Path | None:
    """Return the dataset root. Tries kagglehub, then Kaggle secrets, then a zip file."""
    root = find_dataset_root(DATASET_DIR, Path("/content"))
    if root:
        print("Dataset already present:", root)
        return root
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # 1) kagglehub: a successful download is final; no Kaggle secrets are needed after it
    try:
        import kagglehub

        p = kagglehub.dataset_download(KAGGLE_DATASET)
        root = find_dataset_root(p) or Path(p)
        print("Dataset ready via kagglehub:", root)
        return root
    except Exception as exc:  # noqa: BLE001 - keep trying other options
        print("kagglehub not usable:", type(exc).__name__, str(exc)[:200])

    # 2) Kaggle credentials from Colab Secrets -> Kaggle CLI
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
        from google.colab import userdata  # type: ignore

        user = userdata.get("KAGGLE_USERNAME")
        key = userdata.get("KAGGLE_KEY")
        if user and key:
            kdir = Path.home() / ".kaggle"
            kdir.mkdir(exist_ok=True)
            (kdir / "kaggle.json").write_text(
                json.dumps({"username": user, "key": key}), encoding="utf-8"
            )
            subprocess.run(
                [
                    "kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                    "-p", str(DATASET_DIR), "--unzip",
                ],
                check=True,
            )
            root = find_dataset_root(DATASET_DIR)
            if root:
                print("Dataset ready via Kaggle API:", root)
                return root
    except Exception as exc:  # noqa: BLE001 - keep trying other options
        print("Kaggle API path not usable:", type(exc).__name__, str(exc)[:200])

    # 3) zip in Google Drive or uploaded to /content
    for candidate in (DRIVE_ZIP, Path("/content/ealpr-master.zip")):
        if candidate.exists():
            print("Extracting zip:", candidate)
            with zipfile.ZipFile(candidate) as zf:
                zf.extractall(DATASET_DIR)
            root = find_dataset_root(DATASET_DIR)
            if root:
                print("Dataset ready from zip:", root)
                return root

    if not require_dataset:
        return None

    raise RuntimeError(
        "Dataset not found. Pick ONE option, then run this cell again:\n"
        "  A) Colab Secrets (key icon on the left): add KAGGLE_USERNAME and KAGGLE_KEY.\n"
        "  B) Download ealpr-master.zip from Kaggle in Chrome, put it in Google Drive at "
        "MyDrive/ealpr/ealpr-master.zip.\n"
        "  C) Upload the zip with the Colab Files panel and name it /content/ealpr-master.zip."
    )


_CLASS_DIR_PREFIX = re.compile(r"^\d+_")


def _strip_class_prefix(name: str) -> str:
    """Remove the NN_ index prefix from a classifier folder class name."""
    return _CLASS_DIR_PREFIX.sub("", str(name), count=1)


def ordered_classifier_names(model_names) -> list[str]:
    """Return the classifier class names in class-index order, without the NN_ folder prefix."""
    if isinstance(model_names, dict):
        names = [model_names[k] for k in sorted(model_names, key=lambda k: int(k))]
    else:
        names = list(model_names)
    return [_strip_class_prefix(n) for n in names]


def assert_classifier_classes(model_names, expected_classes: list[str]) -> None:
    """Fail loudly if the trained classifier class order differs from ealpr_char_classes.json."""
    got = ordered_classifier_names(model_names)
    expected = list(expected_classes)
    if got != expected:
        raise AssertionError(
            "Classifier class order mismatch.\n"
            f"model.names : {got}\n"
            f"json classes: {expected}"
        )


def count_epochs(results_csv: Path | str) -> int | None:
    """Count completed epochs from an Ultralytics results.csv (header row excluded)."""
    path = Path(results_csv)
    if not path.exists():
        return None
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return max(len(rows) - 1, 0)


def rebuild_datasets(
    dataset_root: Path,
    work_dir: Path = WORK_DIR,
    splits_csv: Path | str | None = None,
    repo: Path | str = PROJECT_DIR,
) -> Path:
    """Run scripts/audit_and_split.py to audit and rebuild the YOLO datasets."""
    script = Path(repo) / "scripts" / "audit_and_split.py"
    cmd = [
        sys.executable, str(script),
        "--dataset-root", str(dataset_root),
        "--out-dir", str(work_dir),
        "--seed", "42",
    ]
    if splits_csv:
        cmd += ["--splits-from", str(splits_csv)]
    print("RUN:", " ".join(cmd))
    res = subprocess.run(cmd, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError("audit_and_split.py failed")
    return Path(work_dir)
