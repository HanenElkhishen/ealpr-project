# EALPR — Accuracy and Overfitting Protocol

High real-world accuracy and avoiding overfitting are top priorities. A high training score is not success. Success is measured on held-out validation data and, finally, on the locked external test images.

## 1. Metrics that matter

Report these separately; never hide a weak stage behind one overall number.

- Plate detector: Precision, Recall, mAP50, mAP50-95.
- Character detector: Precision, Recall, mAP50, mAP50-95, character-count accuracy.
- Character classifier: top-1 accuracy, top-5 accuracy, per-class accuracy, confusion matrix.
- Full system: plate-found rate, exact-match plate accuracy, character accuracy, Levenshtein distance.
- Groq AI Review: exact-match rate reported separately; never merged into YOLO accuracy.

The main product metric is **exact-match plate accuracy on locked external test images**.

## 2. Split discipline — no leakage

- Split before augmentation. Augmented copies of one image must stay in the same split as the original.
- Split character data by source plate/image, not by individual character crop. Characters from one plate must not appear in both train and validation.
- Detect exact and near-duplicate images before splitting.
- Keep three roles separate:
  - Train: model learning.
  - Validation: early stopping, checkpoint choice, threshold choice, limited tuning.
  - External test: locked until the final evaluation; never used for training or tuning.
- Own trial/street images are external test data. Do not add them to training and then report accuracy on them.
- Record split seed, counts per split, and counts per class.

## 3. Data quality before model tricks

- Audit image-label pairs, empty labels, invalid boxes, wrong classes, and unreadable crops.
- Visually inspect random samples and every class, especially rare or visually similar Arabic letters.
- Check class imbalance across the 27 classes. Prefer collecting/balancing real examples and class-aware sampling/weights over blind duplication.
- Keep plate and character crop margins consistent between training and inference.
- Preserve aspect ratio. Do not stretch characters into a different shape at inference.

## 4. Training rules

- Start from pretrained YOLO weights, not from scratch.
- First run: sensible defaults as a baseline. Change one important variable at a time after that.
- Use early stopping with `patience` and select `best.pt` by validation performance, not `last.pt` by default.
- Track train and validation loss/metrics every epoch. If train keeps improving while validation stalls or worsens, treat it as overfitting and stop/select the earlier best checkpoint.
- Use a fixed seed for comparable runs and save the full training configuration with every run.
- Do not keep increasing epochs just because training accuracy rises.
- Compare model sizes honestly if time allows: nano is the baseline; a larger model is accepted only if validation and latency both justify it.
- Train and infer at compatible image sizes. If plate/character detail is being lost, test a larger `imgsz` on validation before adopting it.

## 5. Augmentation rules for Egyptian plates

Augmentation must imitate real camera variation without changing the character identity.

Allowed, with modest strength:

- Brightness/contrast/HSV changes.
- Small rotation, translation, scale, shear, and perspective changes.
- Mild blur/noise/compression if it resembles real photos.
- Background variation for plate detection.

Forbidden or dangerous:

- `fliplr` / horizontal flip for character detector and classifier: mirrored Arabic characters are not the same characters. Keep `fliplr=0` there.
- Vertical flip for characters.
- Strong mosaic/mixup on character crops if it creates overlapping or unreadable symbols.
- Crops that cut off character strokes.
- Augmenting validation or external test images to inflate scores.

For plate detection, augmentation can be stronger than for character recognition, but flipped plates must not be used to teach character reading.

## 6. Threshold and pipeline tuning

- Tune confidence and IoU/NMS thresholds on validation only.
- Measure duplicate character detections, missed characters, and extra detections separately.
- Verify letters-then-digits ordering on labelled examples; do not assume direction.
- Add sanity checks for expected character count ranges, but never silently invent or delete characters to force a plausible plate.
- Low-confidence results must be labelled `low_confidence`, not presented as certain.

## 7. Error analysis loop

After every serious run, inspect failures by category:

- Plate not found or crop cut off.
- Character missed, duplicated, or merged.
- Similar-letter confusion.
- Digit confusion.
- Wrong ordering.
- Blur, angle, shadow, distance, or occlusion.

Fix the largest real failure category first: labels, split, crop margin, augmentation, image size, threshold, or model size. Do not randomly change many hyperparameters at once.

## 8. Acceptance rule

A model version is accepted only when:

1. Validation metrics are recorded from an actual run.
2. Train/validation curves were inspected for overfitting.
3. `best.pt`, class mapping, configuration, seed, and metrics are saved together.
4. The full pipeline was tested end to end.
5. Final external-test metrics were computed once the model and thresholds were frozen.

No accuracy number may be reported without naming the split, sample count, model version, and date of the run.
