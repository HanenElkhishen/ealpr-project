# Local Model Artifacts

Downloaded from Google Colab training runs. Weights are not committed to Git.

Required bundle (from `02_ARCHITECTURE.md`):

- `ealpr_plate_detector_v1.pt`
- `ealpr_char_detector_v1.pt`
- `ealpr_char_classifier_v1.pt`
- `ealpr_char_classes.json` (must match classifier class order: 17 Arabic letters + 10 Arabic-Indic digits)
- `ealpr_*_v1_metrics.json`
- `README.md` (this file)

## Training record

- Training date: 2026-12-28 (Stage 2–3), Stage 4 pending.
- Dataset version/source: EALPR, Kaggle `mahmoudgafar22/ealpr-master`, split seed 42 (committed `plate_splits.csv`).
- Notebook names: `02_train_plate_detector.ipynb`, `03_train_char_detector.ipynb`, `04_train_char_classifier.ipynb`.
- Split seed: 42.
- Artifact version: `ealpr-v1`.

### Plate detector (`ealpr_plate_detector_v1.pt`)

- Run: `plate_detector_v1_20261228_154141` (Colab T4, YOLOv8n, epochs max 50, patience 12, best.pt).
- Recorded metrics: Precision 0.9924, Recall 0.9907, mAP50 0.9895, mAP50-95 0.8986.
- Note: `epochs_ran` in `ealpr_plate_detector_v1_metrics.json` is 4 because of an export bug (`len(results.curves)` counted metric columns). Real epoch count must be read from the run `results.csv`; export fixed for future runs.

### Character detector (`ealpr_char_detector_v1.pt`)

- Run: `char_detector_v1_20261228_162432` (Colab T4, YOLOv8n, 1 class `char`, epochs max 40, patience 10, best.pt).
- Recorded metrics: Precision 0.9742, Recall 0.9792, mAP50 0.9772, mAP50-95 0.7035, `epochs_ran` 40.

### Character classifier (`ealpr_char_classifier_v1.pt`)

- Run: `char_classifier_v1_20261228_170443` (Colab T4, YOLOv8n-cls, 27 classes, epochs max 30, patience 8, `imgsz=160`, best.pt).
- Recorded metrics: Top-1 0.9951, Top-5 0.9989, `epochs_ran` 18.
- Class mapping `ealpr_char_classes.json` was copied from the same run; `model.names` order (after stripping the `NN_` folder prefix) matches the JSON (verified locally on 2026-12-28).

Metrics above are validation metrics from training runs, not accuracy on external test images.

- How an evaluator obtains the weights: from the Colab Drive folder `MyDrive/ealpr_models/` (and later, if needed, a documented GitHub Release; weights are not committed).
