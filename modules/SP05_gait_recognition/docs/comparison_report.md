# SP05 — Gait Recognition Comparison Report

## 1. Objective and scope

SP05 studies gait-based person identification for the *Intelligent University
Access Monitoring System*. The module uses **CASIA-B silhouette sequences
only** (no pose-based features) and compares:

1. a GEI (Gait Energy Image) + small CNN baseline,
2. a frame-sequence video model built on a frozen CNN encoder, and
3. an end-to-end **GaitSet-style** silhouette set model.

Deliverables include runnable preprocessing/training/evaluation code, a
comparison of methods, documented input/output formats, unit tests, and a
limitations analysis.

## 2. Dataset and evaluation protocol

- **Dataset:** CASIA-B silhouette sequences: 124 subjects, 11 fixed views
  (0°–180° in 18° steps), 13,593 available `(subject, sequence, view)` sequences
  (47 cells missing in the original release), 1,118,373 frames.
- **Preprocessing:** threshold at 20, crop to silhouette bounding box,
  aspect-preserving resize into 64×44, bottom-aligned and horizontally centred.
- **Split used for the new model:** train subjects **001–079** (79 IDs, 8,655
  sequences), test subjects **080–124** (45 IDs, 4,938 sequences). The split
  was changed from the earlier 001–074 / 075–124 split; old artifacts are kept
  locally outside the repository.
- **Identification protocol:** gallery = `nm-01…04`; probes =
  `nm-05,06` (NM, normal), `bg-01,02` (BG, carrying a bag), `cl-01,02`
  (CL, wearing a coat). Rank-1 accuracy is computed per view with gallery
  entries of the identical view excluded, then averaged over the 11 probe
  views.

## 3. Compared methods

| Method | Pipeline | Embedding | Training |
|---|---|---|---|
| **A. GEI CNN** (old baseline) | average all frames of a sequence into one GEI → 3 conv blocks → 128-d | 128 | CNN only, CPU-friendly |
| **B. Video sequence model** (old pipeline) | T frames → frozen CNN per frame → BiLSTM → Transformer → attention pooling | 128 | sequence model only; encoder optionally fine-tuned on single frames |
| **C. GaitSet-style** (new pipeline) | T frames → shared CNN → horizontal pyramid pooling (1/2/4/8/16) → max set pooling over frames → 256-d | 256 | end-to-end on silhouette frames |

Note on the old pipeline: it has **three code stages** (GEI CNN, encoder
fine-tuning on single frames, video sequence model), but **two evaluated
methods** (A and B). Frame fine-tuning only adapts the CNN encoder so that the
sequence model behaves sensibly; it is not a separate recognition method.

### Method C configuration

40 epochs, PK batches of 8 identities × 4 sequences, 16 random frames per
sequence during training, 24 evenly spaced frames at evaluation, random
horizontal flip / ±2 px shift / random erasing augmentation, AdamW with cosine
learning-rate schedule, cross-entropy with label smoothing 0.1 plus batch-hard
triplet loss (margin 0.2, weight 1.0). 1,137,455 parameters, ~24 s/epoch on an
NVIDIA RTX 2060 (6 GB), ~17 min total plus ~1 min for final feature extraction.

## 4. Results (Rank-1 %)

### 4.1 Earlier 74/50 split (reference only)

| Method | NM | BG | CL |
|---|---:|---:|---:|
| A. GEI CNN (`feats_cnn.npy`) | 79.18 | 54.01 | 29.27 |
| B. Video, frozen CNN, CE, 16 frames | 69.55 | 52.01 | 18.18 |
| B. Video, frozen CNN, CE, 32 frames | 74.91 | 54.74 | 18.55 |
| B. Video, frozen CNN, triplet, 16 frames | 66.09 | 51.37 | 20.45 |

### 4.2 Current split (train 001–079 / test 080–124)

| Method | NM | BG | CL |
|---|---:|---:|---:|
| A. GEI CNN checkpoint, trained 001–074, evaluated on test 080–124 | 82.32 | 56.97 | 31.92 |
| **C. GaitSet-style end-to-end, trained 001–079** | **99.60** | **94.95** | **76.36** |
| C. Same model + flip TTA (not saved; slightly lower NM) | 99.49 | 96.26 | 75.76 |

The GEI CNN checkpoint was not retrained after the split changed, so its row is
a reference baseline on the same test subjects (080–124), not a fully matched
retraining; the script in this module now trains it on 001–079. The old video
model (B) was not retrained on the new split and is reported on the old split
only. This is a limitation of the comparison.

### 4.3 Per-view Rank-1 for the GaitSet-style model (%)

| Condition | 000 | 018 | 036 | 054 | 072 | 090 | 108 | 126 | 144 | 162 | 180 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NM | 98.9 | 100.0 | 100.0 | 98.9 | 98.9 | 100.0 | 98.9 | 100.0 | 100.0 | 100.0 | 100.0 | **99.60** |
| BG | 97.8 | 93.3 | 96.7 | 92.2 | 95.6 | 92.2 | 93.3 | 95.6 | 97.8 | 95.6 | 94.4 | **94.95** |
| CL | 74.4 | 76.7 | 73.3 | 78.9 | 90.0 | 85.6 | 83.3 | 76.7 | 76.7 | 64.4 | 60.0 | **76.36** |

For comparison, the GEI CNN baseline ranges over views: NM 75.6–88.9,
BG 47.8–66.7, CL 24.4–45.6, i.e. it is lower at every view and condition.

## 5. Analysis

- **C clearly outperforms A and B.** NM rises from ~82% (A) to 99.6% (C), BG
  from ~57% to 94.95%, and CL from ~32% to 76.36%. The improvement is consistent
  across conditions and views, not driven by one view.
- **Why GEI CNN is weaker:** averaging all frames into one image removes the
  gait dynamics (limb motion over the cycle) and mixes frames; the small CNN
  also overfits the 79 training identities. It is fast and simple, but its CL
  accuracy is poor.
- **Why the old video model is weaker:** the encoder was trained on GEIs, so
  single frames are out of its domain; only the sequence model is trained on
  cached features. Even after frame fine-tuning it remains below the GEI
  baseline, and its embeddings are 128-d without end-to-end feature learning.
- **Why GaitSet-style works better:** the CNN and set pooling are trained
  end-to-end on frames. Set pooling is permutation-invariant and handles
  variable frame counts; horizontal pyramid pooling preserves local body-part
  detail; the triplet loss directly shapes the embedding space used for Rank-1
  matching.
- **Effect of view angle:** NM is 98.9–100% at every view. BG shows mild drops
  at some angles (92.2–97.8%). CL is the hardest condition and varies strongly
  with view: best around 72°–108° (83–90%) and worst at 162°–180° (64.4%,
  60.0%), where a coat occludes shape cues and extreme views are less
  informative.
- **Effect of covariates:** carrying a bag costs ~4.7 points NM→BG, while a
  coat costs ~23.2 points NM→CL. Appearance-changing clothing is the main
  robustness limitation of silhouette gait recognition.
- **Test-time flip:** flip TTA slightly improves BG (96.26%) but lowers NM
  (99.49%) and CL (75.76%), so the saved feature file uses the non-TTA output.

## 6. Compute and implementation comparison

| Method | Hardware used | Training time | Model / feature size |
|---|---|---|---|
| A. GEI CNN | CPU sufficient | ~2 min | ~0.45 MB checkpoint, 128-d |
| B. Video sequence model | CPU | ~12 min encoder fine-tune + ~25 min sequence model | 128-d features; CNN feature cache is large |
| C. GaitSet-style | GPU (RTX 2060) | ~17 min training + ~1 min final features | ~4.6 MB checkpoint, 256-d |

All methods share the same preprocessing, split constants and Rank-1
evaluator, so results are directly comparable on the same manifest order.

## 7. Limitations and threats to validity

1. **Lab benchmark only.** CASIA-B silhouettes are clean, fixed-view and
   background-subtracted. Real campus CCTV introduces tracking errors,
   occlusion, crowds, illumination and scale changes not represented here; no
   real-world validation has been done.
2. **Clothing and carrying conditions.** CL accuracy (76.36%) is far below NM,
   especially at oblique/back views. BG is also below NM. Robustness to
   appearance change requires more augmentation or multi-modal cues in a real
   deployment.
3. **Small test population.** Only 45 test identities and one train/test split.
   No confidence intervals, multi-seed runs or cross-validation are reported;
   differences of a few points are not statistically established.
4. **Old methods were not retrained on the new split.** The GEI CNN row uses a
   checkpoint trained on 001–074; the video model has only old-split results.
   Their comparison to C is therefore indicative, not a strict controlled
   comparison on identical training data.
5. **Threshold not calibrated.** `gait_interface.match()` uses a placeholder
   cosine threshold of 0.5. Open-set rejection (unknown subjects) has not been
   evaluated; all reported metrics are closed-set Rank-1.
6. **No uncertainty or quality gating.** Sequences with too few usable frames,
   poor silhouettes or occlusions are not explicitly detected or rejected.
7. **Privacy and ethics.** Gait data is biometric data. Use only authorized,
   consented datasets; follow the project's data-protection rules (SP14) and
   treat gait as supporting evidence, not sole proof of identity.

## 8. Conclusion

The end-to-end GaitSet-style model is the recommended approach for SP05: it
improves Rank-1 substantially over both old pipelines, especially under bag and
coat conditions, with manageable training cost on a modest GPU. The GEI CNN is
kept as a fast CPU baseline. Before integrating into the live system, the
module still needs real-camera validation, open-set threshold calibration,
robustness testing under occlusion and clothing change, and coordination with
SP03 (track input) and SP15 (orchestration) using the `gait_interface.py`
contract.
