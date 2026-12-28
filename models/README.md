# Local Model Artifacts

Downloaded from Google Colab training runs. Weights are not committed to Git.

Required bundle (from `02_ARCHITECTURE.md`):

- `ealpr_plate_detector_v1.pt`
- `ealpr_char_detector_v1.pt`
- `ealpr_char_classifier_v1.pt` (waiting for Notebook 04)
- `ealpr_char_classes.json` (must match classifier class order: 17 Arabic letters + 10 Arabic-Indic digits; waiting for Notebook 04)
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

- Pending Notebook 04. Class mapping file `ealpr_char_classes.json` will be copied from the same run and checked against `model.names` order before inference.

Metrics above are validation metrics from training runs, not accuracy on external test images.

- How an evaluator obtains the weights: from the Colab Drive folder `MyDrive/ealpr_models/` (and later, if needed, a documented GitHub Release; weights are not committed).
