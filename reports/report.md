# GestureFlow: Touchless Presentation Control via Real-Time Hand Gesture Recognition

**Author:** Dias Sagatov  
**Project:** SIS final submission  
**Date:** 23 December 2026

## Abstract

GestureFlow lets a presenter control slides from an ordinary webcam with four static hand gestures: one finger (Next), V sign (Previous), OK (Start presentation) and rock sign (End presentation). We compared 17 recognisers, from a non-AI skin-colour baseline and hand-written finger rules to classical machine learning, neural networks on landmarks and fine-tuned image CNNs, on the public HaGRIDv2 dataset (1,308,352 annotated hands, 64,155 people) with subject-disjoint splits. A LightGBM classifier on 82 landmark features reached **99.26% macro-F1** and a **0.70% false-trigger rate** on 15,440 unseen hands, 24x fewer accidental commands than the rule baseline (17.0%), in 0.9 ms per frame on a laptop CPU. A finite-state machine turns frame predictions into keystrokes and ships as a one-click Windows app (`run.bat`). In a live webcam test the system executed 93.3% of 120 requested commands correctly, with 1 false trigger in 3.0 minutes of natural talking.

## 1. Problem and motivation

Presenters are tied to the laptop keyboard or a physical clicker. The concept phase identified the core risk: simple rule-based video analysis is brittle under changing light and backgrounds, and speakers move their hands constantly, so the main engineering problem is not recognising a gesture once but **never firing a command by accident**. Target users are lecturers, students defending projects and lab presenters.

Research questions:

1. How much does learning improve over hand-written geometry rules and a classic colour/contour baseline?
2. Do image CNNs beat lightweight models on hand landmarks, and at what CPU cost?
3. Which preprocessing steps matter, and how much data is needed?
4. Does the complete system meet the concept target of > 90% correct triggers in live use?

## 2. System overview

![pipeline](figures/pipeline.png)

| Gesture (HaGRID class) | Command | Key |
|---|---|---|
| `one` | Next | `right` |
| `peace` | Previous | `left` |
| `ok` | Start presentation | `f5` |
| `rock` | End presentation | `esc` |

All other hand poses, and hands with no gesture, form the class `other`, which must never produce a key.

## 3. Data

**Source.** HaGRIDv2 (Kapitanov et al., WACV 2024; Nuzhdin et al., 2024) contains 34 gesture classes. Its annotation release includes MediaPipe hand landmarks for 1,308,352 hands in 1,024,977 images of 64,155 people, so landmark models can be trained without the 1.5 TB of images.

**Classes.** The four command gestures keep their labels. `other` is built from all 30 remaining classes (including `peace_inverted`, `two_up`, `three`, `point` and `no_gesture`), with an equal cap per source class, so negatives cover the full range of poses a speaker produces, including close look-alikes of the commands.

**Splits.** HaGRID's train/val/test splits are subject-based; we verified this: train/val share 0 people, val/test 0 and train/test 2 out of 64,155. All scores are therefore on people the models have never seen.

![dataset](figures/dataset.png)

**Coordinate check.** MediaPipe normalises x by image width and y by height, which distorts hand geometry on non-square photos. We read the true size of every sampled image from its JPEG header (one HTTP range request per image, 64,080 images, no full download) and converted landmarks back to isotropic pixels. To confirm the convention we re-ran MediaPipe on 60 original images: the median deviation from the annotation was 0.18% of the image size (90% of hands within 2%).

**Normalisation.** (1) wrist moved to the origin, (2) division by palm size (largest wrist-MCP distance), (3) x mirrored when the palm cross-product is negative, so left and right hands share one canonical form. Rotation is kept on purpose: HaGRID separates `peace` from `peace_inverted` only by orientation. Optional engineered features add 15 joint angles, 10 fingertip distances, 5 tip-to-wrist distances and 5 finger directions (sin/cos), giving 82 inputs (`[full]`) instead of 42 (`[raw]`).

![poses](figures/mean_poses.png)

## 4. Methods

| Family | Models | Input |
|---|---|---|
| No-AI baseline (concept) | YCrCb skin mask, largest contour, convexity defects, finger counting | hand crop |
| Geometry rules (concept) | finger extended/folded from joint angles + decision table; 3 thresholds grid-searched on train | landmarks |
| Classical ML | k-NN, Logistic Regression, SVM (RBF), Random Forest, LightGBM | landmarks, raw or full features |
| Neural nets on landmarks | MLPs (128x64, 256x128, 256x256x128), AdamW, cosine LR, label smoothing, class weights, rotation/scale/aspect/jitter augmentation, early stopping; exported to pure NumPy | landmarks |
| Image CNNs | MobileNetV3-Small, ResNet-18, EfficientNet-B0, ImageNet weights, full fine-tuning on CPU | 128 px hand crop |

Hyper-parameters were chosen on the validation split only; the test split was used once per final model. **Metrics.** Accuracy and macro-F1; **false-trigger rate (FTR)** = share of `other` hands classified as a command; command recall; FTR/recall at the app's 0.8 confidence threshold; CPU latency for one hand (batch = 1, median and p95 over 300 calls, as in the live loop) and serialized size.

## 5. Results

### 5.1 Landmark models (HaGRID test, 15440 hands)

| Model | macro-F1 | Accuracy | FTR | FTR@0.8 | Recall@0.8 | Latency ms | p95 ms | Size |
|---|---|---|---|---|---|---|---|---|
| LightGBM [full] | 99.26 | 99.22 | 0.70% | 0.55% | 99.06% | 0.93 | 2.08 | 6.5 MB |
| LightGBM [raw] | 99.17 | 99.11 | 0.85% | 0.66% | 98.98% | 0.61 | 0.85 | 11.6 MB |
| MLP 256x256x128 [raw, aug] | 99.16 | 99.11 | 0.85% | 0.22% | 98.59% | 0.06 | 0.07 | 433 KB |
| Random Forest [full] | 99.15 | 99.09 | 0.66% | 0.15% | 97.52% | 16.36 | 31.36 | 42.1 MB |
| SVM (RBF) [raw] | 99.11 | 99.05 | 1.16% | 0.35% | 98.59% | 0.33 | 0.68 | 298 KB |
| MLP 128x64 [full, aug] | 99.10 | 99.04 | 0.99% | 0.24% | 98.50% | 0.40 | 0.81 | 77 KB |
| SVM (RBF) [full] | 99.10 | 99.03 | 1.05% | 0.53% | 98.49% | 0.61 | 0.79 | 662 KB |
| Random Forest [raw] | 99.01 | 98.94 | 0.97% | 0.22% | 96.91% | 12.95 | 22.48 | 59.8 MB |
| k-NN [full] | 98.91 | 98.83 | 1.45% | 0.74% | 98.27% | 8.14 | 11.25 | 13.6 MB |
| Logistic Regression [full] | 98.88 | 98.80 | 1.40% | 0.31% | 98.02% | 0.57 | 1.35 | 5 KB |
| k-NN [raw] | 98.82 | 98.72 | 1.80% | 0.83% | 98.38% | 4.55 | 16.74 | 7.1 MB |
| Logistic Regression [raw] | 98.23 | 98.06 | 3.05% | 0.94% | 97.21% | 0.24 | 0.58 | 3 KB |
| Rules | 93.90 | 93.12 | 16.97% | 16.97% | 98.60% | 0.16 | 0.18 | 0 KB |

![models](figures/models_f1_ftr.png)

Every learned model beats the rules by a wide margin: macro-F1 98.2-99.3% against 93.9%, and FTR 0.66-3.05% against 17.0%. The rules fail mainly on `other`: look-alike poses (two fingers together, three fingers, pointing) satisfy the finger state table. Engineered features help the weaker models most (k-NN, logistic regression) and matter little for trees and SVM, which learn the interactions themselves.

![confusion](figures/confusion.png)

![speed](figures/speed_accuracy.png)

### 5.2 Model selection

The rule was fixed before reading the test numbers: p95 latency <= 5 ms and size <= 10 MB (MediaPipe already needs 16 ms per frame), then the highest macro-F1 minus FTR. Random Forest and k-NN fail the budget. **Selected: LightGBM [full]** (F1 99.26%, FTR 0.70%, p95 2.1 ms, 6.5 MB). The runner-up is MLP 256x256x128 [raw, aug] (score 0.9832 vs 0.9856).

![threshold](figures/threshold.png)

The app's confidence threshold of 0.8 moves the operating point to fewer false triggers at a small cost in per-frame recall; the FSM hold requirement then removes almost all remaining single-frame errors.

### 5.3 Pixels vs landmarks on the same images

A subject-disjoint image subset was downloaded (train 2 000, val 500, test 1 500 hands, balanced). Only the needed JPEGs were fetched from the 40 GB class archives with HTTP range requests.

| Model | macro-F1 | Accuracy | FTR | Latency ms | Size |
|---|---|---|---|---|---|
| LightGBM [full] | 42k train | 99.20 | 99.20 | 1.00% | 1.01 | 6.5 MB |
| k-NN [full] | 42k train | 99.00 | 99.00 | 1.33% | 7.37 | 13.6 MB |
| MLP 128x64 [full, aug] | 42k train | 99.00 | 99.00 | 1.00% | 0.66 | 77 KB |
| SVM (RBF) [full] | 2k train (equal data) | 98.87 | 98.87 | 1.33% | 0.56 | 243 KB |
| SVM (RBF) [full] | 42k train | 98.87 | 98.87 | 1.67% | 0.67 | 662 KB |
| MLP 256x128 [full, aug] | 2k train (equal data) | 98.80 | 98.80 | 2.00% | 0.64 | 219 KB |
| LightGBM [full] | 2k train (equal data) | 98.60 | 98.60 | 2.67% | 1.24 | 3.2 MB |
| Logistic Regression [full] | 42k train | 98.54 | 98.53 | 1.67% | 0.59 | 5 KB |
| ResNet-18 (hand crop 128px) | 96.99 | 97.00 | 9.00% | 33.34 | 42.7 MB |
| EfficientNet-B0 (hand crop 128px) | 96.85 | 96.87 | 10.33% | 16.33 | 15.6 MB |
| MobileNetV3-Small (hand crop 128px) | 94.06 | 94.13 | 17.67% | 8.01 | 5.9 MB |
| MLP 128x64 [full, aug] | end-to-end MediaPipe | 93.84 | 93.60 | 1.33% | 0.52 | 77 KB |
| LightGBM [full] | end-to-end MediaPipe | 93.78 | 93.53 | 1.33% | 0.82 | 6.5 MB |
| k-NN [full] | end-to-end MediaPipe | 93.75 | 93.53 | 1.67% | 7.89 | 13.6 MB |
| Logistic Regression [full] | end-to-end MediaPipe | 93.53 | 93.27 | 1.00% | 0.62 | 5 KB |
| SVM (RBF) [full] | end-to-end MediaPipe | 93.17 | 92.93 | 2.00% | 0.65 | 662 KB |
| Skin colour + contours (no AI) | 20.44 | 24.00 | 39.00% | 0.68 | 0 KB |

![image](figures/image_benchmark.png)

The colour/contour baseline from the concept reaches only 20.4% macro-F1: skin thresholds catch faces, arms and warm backgrounds, and finger counting cannot separate `one`, `peace` and `rock` reliably. The concept expected 65-70%; on varied real photos it is far lower. The best CNN (ResNet-18) reaches 97.0% with 2 000 training crops, needs 33 ms per crop and 43 MB. With the *same* 2 000 training hands a landmark model already gets 98.9%: MediaPipe removes background, lighting and skin tone before classification, which is why landmarks need far less data. End-to-end, with our own MediaPipe on the full 720p frame and missed detections counted as errors, MLP 128x64 [full, aug] scores 93.8% (hand found in 93.5% of frames). Missed hands are the dominant error source; they cost a slower trigger, never a wrong command.

![cnn](figures/cnn_curves.png)

### 5.4 Ablations and learning curve

| model | variant | macro_f1 | ftr |
|---|---|---|---|
| MLP 256x128 [full, aug] | no augmentation | 99.23 | 0.90% |
| MLP 256x128 [full, aug] | no aspect fix, no chirality | 99.06 | 1.12% |
| LightGBM [full] | no aspect fix, no chirality | 99.14 | 0.92% |
| MLP 256x128 [full, aug] | no chirality canon | 99.01 | 1.03% |
| LightGBM [full] | no chirality canon | 99.25 | 0.66% |
| MLP 256x128 [full, aug] | no aspect fix | 99.13 | 0.70% |
| LightGBM [full] | no aspect fix | 99.20 | 0.83% |
| LightGBM [full] | full pipeline | 99.26 | 0.70% |
| MLP 256x128 [full, aug] | full pipeline | 99.16 | 0.72% |

![ablation](figures/ablation.png)

Removing **both** aspect correction and chirality canonicalisation raises the false-trigger rate for both models (MLP 256x128 [full, aug] 0.72% -> 1.12%; LightGBM [full] 0.70% -> 0.92%). Removing only one of them gives mixed changes of about +-0.15 pp, close to the statistical noise of the metric (standard error ~0.11 pp with 5,440 negative test hands), so the two steps are partly redundant: with 42 k training hands the models can learn around one distortion but not both. Augmentation lowers the MLP's FTR. We keep all steps; they cost nothing at inference.

![lc](figures/learning_curve.png)

LightGBM reaches 98.7% F1 with 1,272 hands and 99.26% with 42,400; FTR keeps falling with more data, which justifies using the large public dataset rather than only self-recorded samples.

## 6. From predictions to keystrokes: the trigger FSM

States: IDLE -> ARMING -> (fire) -> COOLDOWN -> LOCKED -> IDLE. A frame counts only if the top class is a command with probability >= 0.8. A command fires after it has been held for 0.5 s (Next/Previous) or 0.8 s (Start/End, the concept's value), with >= 80% agreeing frames in the window; gaps under 0.2 s are bridged. After firing: 1.0 s global cooldown, and the same gesture must be released before it can fire again, so holding a finger up never skips several slides.

**Bug found in live testing.** The first version measured the hold time only inside the sliding window, so it could never reach the threshold except when a frame happened to land on the window edge; at ~19 FPS a perfectly recognised V sign needed 2-3 s. Per-frame logs from the webcam showed confidence 1.00 throughout, which isolated the problem to the FSM. After the fix, replaying the same recording fires after 0.50-0.57 s; a regression test checks timing at random 15-25 FPS for all four commands.

## 7. Live evaluation

Protocol (concept target: > 90% over 30 triggers per gesture): the app requested 120 commands in random order; a trial is correct if the requested command fires within 4 s. Then 3.0 min of natural talking with gestures but no commands measured false triggers. Laptop webcam, indoor light.

| Gesture | Correct | Wrong command | Missed | Accuracy | Prompt to command* |
|---|---|---|---|---|---|
| one (Next) | 29/30 | 1 | 0 | 96.7% | 2.21 s |
| peace (Previous) | 29/30 | 0 | 1 | 96.7% | 2.10 s |
| ok (Start) | 26/30 | 1 | 3 | 86.7% | 2.53 s |
| rock (End) | 28/30 | 0 | 2 | 93.3% | 2.71 s |

\* includes reading the prompt and raising the hand; the FSM itself adds the 0.5 / 0.8 s hold.

**Overall: 93.3%** (meets the 90% target; per gesture, ok (Start) stays below 90%). False triggers during talking: **1** in 3.0 min.

The weakest gesture was **ok (Start)** (86.7%, 3 missed, 1 wrong): the thumb-index ring is often partly hidden from a frontal webcam, so it falls back to `other` and the trial times out. Most errors were misses (no command) rather than wrong commands, which is the intended failure mode of the FSM.

![live](figures/live_test.png)

## 8. Application

* **Start:** double-click `run.bat` (first start creates the Python environment and installs dependencies). Click into PowerPoint / Google Slides / a PDF viewer so it has focus, then use gestures.
* **Preview window:** skeleton, class probabilities, FSM state and hold progress bar; always on top, can be minimised.
* **Controls:** `P` pause in the preview, `Ctrl+Alt+P` global pause, `Q` quit. `run.bat dry` shows commands without sending keys. Every fired command is logged to `reports/live_log.csv`.
* **Configuration:** `config.yaml` maps gestures to keys (e.g. Ctrl+F5 for Google Slides) and sets the FSM thresholds.
* **Personalisation:** `run.bat collect` records own samples; `scripts/07_finetune_own_data.py` evaluates and fine-tunes on them.
* **Quality:** 51 automated tests (normalisation invariances, rules, FSM timing and debouncing, key sending, an end-to-end scripted presentation through the full pipeline, model save/load and NumPy-vs-PyTorch equivalence).

## 9. Limitations and future work

* HaGRID landmarks are 2-D; depth (z) from the live detector is discarded to match the training data.
* Live evaluation covers one presenter and one webcam; more people, lighting conditions and distances are needed.
* Only static gestures; swipes would need a sequence model (e.g. GRU on landmark windows).
* Missed detections at large distances (small hands in a 720p frame) are the main residual error; a higher input resolution or a cropped region of interest would help.

## 10. Conclusion

Learning on hand landmarks is the right trade-off for this task. It is 24x safer than hand-written rules, far more accurate than the colour-based baseline, as accurate as image CNNs with a fraction of the data and compute, and fast enough to add almost nothing to MediaPipe's per-frame cost. Combined with a carefully tested trigger FSM it gives a practical, hardware-free presentation remote.

## References

1. Kapitanov A. et al. *HaGRID - HAnd Gesture Recognition Image Dataset.* WACV 2024.
2. Nuzhdin A. et al. *HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition.* arXiv:2412.01508, 2024.
3. Zhang F. et al. *MediaPipe Hands: On-device Real-time Hand Tracking.* arXiv:2006.10214, 2020.
4. Ke G. et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
5. Howard A. et al. *Searching for MobileNetV3.* ICCV 2019.
6. Chai D., Ngan K. *Face segmentation using skin-color map in videophone applications.* IEEE TCSVT, 1999.

## Appendix: reproducing the results

```
run.bat research   # dataset, verification, all models, image experiments, selection, report
run.bat test
run.bat livetest
run.bat report
```
Raw results: `reports/results/**/*.json`; tuning logs: `reports/results/tuning.json`.
