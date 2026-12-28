# Real Validation Evaluation — 2026-12-28

Script: `scripts/evaluate_validation.py`. Raw results: `reports/validation_eval/validation_eval.json`.

Dataset: Kaggle `mahmoudgafar22/ealpr-master` (same raw dataset used in Colab).
Split: locked `reports/stage1_audit/splits/plate_splits.csv` (not changed).

## Model artifacts (local `models/`)
- `ealpr_plate_detector_v1.pt` (classes: `{0: 'license_plate'}`)
- `ealpr_char_detector_v1.pt` (classes: `{0: 'char'}`)
- `ealpr_char_classifier_v1.pt` (27 classes, raw names `00_أ` ... `26_٩`)
- `ealpr_char_classes.json` (27 classes)
- Class order check: `model.names` (prefix stripped) == `ealpr_char_classes.json` -> MATCH.
- torch 2.16.0, ultralytics 8.4.264 installed in `.venv`.

## Sample
- Validation plate ids: 417.
- Evaluated: 380.
- Excluded from exact-match: 15 multi-box vehicle labels, 21 without character labels, 1 unreadable vehicle image (`2018`, truncated file).

## Ground-truth reading order
Ground truth text uses the Egyptian reading: letters (right block) right-to-left, then Arabic-Indic digits (left block) left-to-right.
Checked on labelled plate `0001`: right block letters (right to left) س ط ن, left block digits (left to right) ٧ ١ ٢ ٦ -> `سطن٧١٢٦`.

## End-to-end pipeline on vehicle images (real models, defaults)
- Exact match: 345 / 380 = 90.79%
- Status: success 373, low_confidence 7, no_plate 0, error 0
- Plate detection recall (IoU >= 0.5): 100% at conf 0.10, 0.15, 0.20, 0.25, 0.30, 0.40
- Mean processing time: 288 ms per image (CPU, after model load)
- Characters below classifier conf 0.50: 7 of 2138
- Low-confidence flag: 7 plates flagged, all 7 were wrong; 0 correct plates were flagged

### Error categories (35 failed plates)
| category | count | notes |
|---|---|---|
| wrong_classification | 7 | 0221 (١١١->أأأ), 0459, 0681, 0786, 1230, 1456, 1974 |
| extra_char | 17 | 13 show an unmatched extra detection box on the ground-truth crop |
| missed_char | 3 | 0788, 1394, 1906 |
| mixed | 8 | mostly ١ misread as أ plus a shifted/extra character |
| plate_not_detected / plate_box_poor / no_chars_detected | 0 | |

- 10 of 35 failures involve ١ misread as أ.
- Some extra_char cases are incomplete dataset labels, not pipeline errors: `1494` labels only 3 letters though the plate visibly has 4 digits; `1264` and `1265` label only 3 digits.

## Character detector on ground-truth plate crops
- GT character boxes: 2116 (380 plates)
- Matched at conf 0.25, IoU >= 0.5: 2107 -> box recall 99.57%
- Plates with all GT boxes found: 373 / 380
- Missed GT boxes: 9 on 7 plates; only 3 of the 9 appear at low conf (0.05-0.25)
- Duplicate detections after dedup: 0
- Unmatched predicted boxes (false positives): 35 across 380 plates
- Per-plate median box IoU: 0.8736; 18/380 plates < 0.75; 0 plates < 0.50
- Recall by conf: 0.10 -> 0.9944, 0.15 -> 0.9944, 0.20 -> 0.9940, 0.25 -> 0.9937, 0.30 -> 0.9933, 0.40 -> 0.9920

## Classifier on ground-truth character crops (5% margin)
- 2090 / 2116 = 98.77%
- Errors by GT class: ١: 12, أ: 4, ر: 2, ٥: 2, then 1 each for ٦، ل، ٩، ج، ٤، س

## Is mAP50-95 = 0.7035 the cause of errors? (evidence)
No, not the main cause:
1. Box recall at IoU >= 0.5 is 99.57% and per-plate median IoU is 0.87; no plate has median IoU below 0.50.
2. The pipeline had 0 plate-not-detected and 0 no-character cases; missed_char is only 3 / 380.
3. Most failures are extra detections (false positives) and ١ -> أ confusion. Lower mAP50-95 means looser box tightness on small blurry characters, but the 5% margin crop still contains the character and is classified correctly in those cases.

## Threshold review
- Plate conf 0.25: recall is 100% at 0.25 and stays 100% down to 0.10. Keep 0.25 (no gain from lowering).
- Char det conf 0.25: recall 99.37%; lowering to 0.10 adds only 0.07% recall and more false positives. Keep 0.25.
- Classifier conf 0.50: flags 7 wrong plates and 0 correct plates. Keep 0.50.

## Streamlit real-upload smoke test (browser, real models, default DB)
- Uploaded real image `0001.jpg` (66,497 bytes) in Read Plate and clicked "Read Plate".
- Result: status `success`, plate `سطن٧١٢٦`, annotated image + plate crop shown.
- SQLite `database/ealpr.db`: 1 record `66b58c58ad234077a7df8d426e58eda4`, source `streamlit`, processing_ms 18509 (includes first model load), images saved in `data/app_images/`.
- History page shows the record and per-character table; Dashboard shows Total records 1, Today 1, Successful reads 1, Success rate 100.0%.
- Sample images: `reports/validation_eval/samples/0001_annotated.jpg`, `0001_plate_crop.jpg`.
