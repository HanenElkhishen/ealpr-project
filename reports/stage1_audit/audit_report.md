# EALPR Stage 1 — Dataset Audit and Split Report

Generated from actual files by `scripts/audit_and_split.py`.

Dataset root: `/kaggle/input/ealpr-master`

## Counts
- Vehicle images: 2087 (valid labels: 2087, boxes: 2143)
- Vehicle label files: 2087 (empty: 0, invalid lines: 0, multi-box files: 51)
- Images without label file: 0; label files without image: 0
- Plate crops: 2069
- Character label files: 1983 (valid: 1952, boxes: 10636, empty: 5, invalid lines: 1)
- Plate crops without character labels: 72
- Character crops: 10505 (parsed: 10505, unparsable names: 0, unknown symbols: 0)
- Total plate ids: 2087

## Character classes
- classes.txt count: 27
- Per-class crop counts:
  - `أ`: 458
  - `ب`: 207
  - `ج`: 221
  - `د`: 344
  - `ر`: 374
  - `س`: 423
  - `ص`: 144
  - `ط`: 155
  - `ع`: 316
  - `ف`: 188
  - `ق`: 207
  - `ل`: 210
  - `م`: 602
  - `ن`: 261
  - `ھ`: 274
  - `و`: 261
  - `ى`: 214
  - `٠`: 1
  - `١`: 1361
  - `٢`: 424
  - `٣`: 392
  - `٤`: 598
  - `٥`: 629
  - `٦`: 1005
  - `٧`: 550
  - `٨`: 291
  - `٩`: 395

## Splits
- Seed: 42, val fraction target: 0.2
- Groups: 1840, multi-member groups: 178
- Train plate ids: 1670, Val plate ids: 417
- Rare classes forced into train: ['٠']
- Rare plates forced into train: ['1981']
- Duplicate scan: hashed 4154, unreadable 2, exact-duplicate pairs 59, near-duplicate pairs 441 (dhash distance <= 6)

## Training data prepared
- Plate detector: {'train': 1670, 'val': 417, 'skipped_no_label': 0, 'skipped_unreadable': 0}
- Character detector: {'train': 1584, 'val': 406, 'skipped_no_label': 79, 'skipped_unreadable': 0}
- Character classifier: {'train': 8286, 'val': 2219, 'skipped_unknown': 0, 'skipped_unreadable': 0}

## External test
External test images are NOT part of this split. Collect them separately and register them in `external_test/external_test_registry.csv` with manually verified plate strings.

## Issues
- None recorded.
