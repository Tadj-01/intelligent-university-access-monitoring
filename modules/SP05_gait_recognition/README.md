# SP05 — Gait Recognition Study

Person identification from walking silhouettes using the **CASIA-B** dataset.
This module compares a lightweight GEI + CNN baseline and a frame-sequence video
model with a stronger end-to-end **GaitSet-style** set model trained on GPUs.
Only silhouette data is used (no pose branch).

Part of the *Intelligent University Access Monitoring System* (SP05, team
Bouacha Abdennour / Khial Abderrahmane).

## Directory structure

```
modules/SP05_gait_recognition/
├── README.md
├── requirements.txt
├── docs/
│   └── comparison_report.md       # methods, results, analysis and limitations
├── src/
│   ├── preprocess_casia_b.py      # CASIA-B PNG -> aligned 64x44 tensors + manifest
│   ├── evaluate_rank1.py          # Rank-1 protocol evaluator
│   ├── show_results.py            # score every results/feats_*.npy
│   ├── train_gei_cnn.py           # old pipeline, stage 1: GEI + CNN baseline
│   ├── finetune_cnn_on_frames.py  # old pipeline, stage 2: frame fine-tuning
│   ├── train_video_sequence_model.py # old pipeline, stage 3: frozen CNN + BiLSTM/Transformer
│   ├── train_gaitset_model.py     # new pipeline: end-to-end GaitSet-style model
│   └── gait_interface.py          # runtime embed()/match() helpers for SP03/SP15
└── tests/
    └── test_gait_module.py        # fast unit tests (no dataset/weights needed)
```

The repository does **not** contain the CASIA-B dataset, trained weights
(`*.pt`), cached features (`*.npy`) or large result files. They are ignored or
generated locally under `modules/SP05_gait_recognition/results/`.

## Dataset setup

Download **CASIA-B** (silhouette sequences, 124 subjects, 11 views, research
use only; cite Yu et al., ICPR 2006) and place the raw folder at either:

- `modules/SP05_gait_recognition/data/CASIA-B/` (default; ignored by git), or
- any folder pointed to by the `GAIT_DATA_DIR` environment variable that
  contains `CASIA-B/` and the generated `CASIA-B-64x44/`.

Run commands from the repository root.

```powershell
# count what is on disk
python modules/SP05_gait_recognition/src/preprocess_casia_b.py --check
# build aligned 64x44 uint8 tensors + manifest.csv (~2.9 GB)
python modules/SP05_gait_recognition/src/preprocess_casia_b.py
```

Preprocessing thresholds at 20, crops to the silhouette bounding box, resizes
with preserved aspect ratio into a 64x44 canvas, bottom-aligns and horizontally
centres it.

## Installation

```powershell
pip install -r modules/SP05_gait_recognition/requirements.txt
# Optional but recommended for the GaitSet-style model (GPU build):
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

The old pipeline runs on CPU. The new model trains in ~17 min on an RTX 2060
(6 GB); CPU training is possible but very slow.

## Quick start

```powershell
# smoke test of the protocol with random features (~2% Rank-1)
python modules/SP05_gait_recognition/src/evaluate_rank1.py

# --- Old pipeline (CPU, ~15-25 min total) ---
python modules/SP05_gait_recognition/src/train_gei_cnn.py              # ~2 min  -> feats_cnn.npy
python modules/SP05_gait_recognition/src/finetune_cnn_on_frames.py     # ~12 min -> cnn_frames.pt
python modules/SP05_gait_recognition/src/train_video_sequence_model.py # ~25 min -> feats_video.npy

# --- New pipeline (GPU recommended, ~17 min) ---
python modules/SP05_gait_recognition/src/train_gaitset_model.py
python modules/SP05_gait_recognition/src/train_gaitset_model.py --eval-only  # recompute features

# Show all scores and a single feature file
python modules/SP05_gait_recognition/src/show_results.py
python modules/SP05_gait_recognition/src/evaluate_rank1.py modules/SP05_gait_recognition/results/feats_gaitset.npy
```

Outputs are written to `modules/SP05_gait_recognition/results/`:

- `feats_*.npy`: feature matrices in manifest order, used by evaluation
- `cnn_gei.pt`, `cnn_frames.pt`, `video_seq.pt`, `gaitset.pt`, `gaitset_final.pt`: local checkpoints

## Methods and results

Protocol: **train 001–079**, **test 080–124**; gallery `nm-01…04`; probes
`nm-05,06` (NM), `bg-01,02` (BG), `cl-01,02` (CL); Rank-1 averaged over 11
probe views with identical-view gallery entries excluded.

New split, Rank-1 (%):

| Method | NM | BG | CL |
|---|---:|---:|---:|
| Old GEI CNN checkpoint (trained 001–074, evaluated on test 080–124) | 82.32 | 56.97 | 31.92 |
| **GaitSet-style end-to-end** (trained 001–079, 24 frames) | **99.60** | **94.95** | **76.36** |
| Same + flip test-time augmentation (not saved) | 99.49 | 96.26 | 75.76 |

The old video sequence model was only evaluated on the earlier 74/50 split
(NM 66–75, BG 51–55, CL 18–20) and was not retrained after the split change.
See [`docs/comparison_report.md`](docs/comparison_report.md) for the full
comparison, per-view results, compute costs and limitations.

## Input / output format

**Training / evaluation**

- Input sequence: `[T, 64, 44]` `uint8` silhouettes in `0..255`, one file per
  `(subject, sequence, view)` at `CASIA-B-64x44/<subject>_<sequence>_<view>.npy`.
- `manifest.csv` lists the 13,593 sequences in a fixed order.
- Every `results/feats_*.npy` is `[13593, D]` float32 aligned with that order
  (`D = 128` for old models, `D = 256` for GaitSet).
- `evaluate_rank1.py <feats.npy>` prints Rank-1 per condition and view.

**Runtime helper (`src/gait_interface.py`)**

For SP03/SP15, after training a local checkpoint:

```python
from gait_interface import GaitRecognizer, match

rec = GaitRecognizer("modules/SP05_gait_recognition/results/gaitset.pt")
q = rec.embed(frames)   # frames: [T, 64, 44] aligned silhouette sequence -> [256] float32 (L2-normalised)
result = match(q, gallery_embeddings, gallery_ids, threshold=0.5)
# {"identity": "080" or None, "candidate": "080", "score": 0.87, "decision": "match" | "no_match"}
```

`preprocess_casia_b.align(mask_image)` converts a raw silhouette crop (PIL /
OpenCV mask) to the 64x44 format. The threshold is a placeholder until
calibrated on validation data.

## Tests

```powershell
python -m pytest modules/SP05_gait_recognition/tests -q
```

Tests cover the split/protocol constants, synthetic Rank-1 correctness,
matching/threshold logic, and model forward shapes. They need no dataset or
trained weights (`torch` must be installed).

## Limitations (summary)

CASIA-B is a controlled lab dataset with clean silhouettes and 11 fixed views.
The model is **not validated on real campus CCTV** (occlusion, crowds, day/night
lighting, camera angles, clothing variation, tracking errors). Carrying a bag
(BG) and especially wearing a coat (CL) still reduce accuracy (CL Rank-1
76.36%). Results are from a single split and single training run; the old
baseline checkpoint predates the split change and the decision threshold is not
calibrated. Use only with authorized, consented data and integrate as a
supporting signal, not sole proof of identity. Full discussion in
[`docs/comparison_report.md`](docs/comparison_report.md).
