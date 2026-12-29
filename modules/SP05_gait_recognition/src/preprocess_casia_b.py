"""CASIA-B -> aligned 64x44 tensors. Also holds the shared paths and protocol.

    python modules/SP05_gait_recognition/src/preprocess_casia_b.py --check
    python modules/SP05_gait_recognition/src/preprocess_casia_b.py

Set GAIT_DATA_DIR to the folder that contains CASIA-B/ and CASIA-B-64x44/
(default: modules/SP05_gait_recognition/data/).
"""

import csv
import os
import sys
from glob import glob
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
CASIA = DATA / "CASIA-B"
PRE = DATA / "CASIA-B-64x44"
H, W = 64, 44

V = ["%03d" % (18 * i) for i in range(11)]
TR = ["%03d" % i for i in range(1, 80)]
TE = ["%03d" % i for i in range(80, 125)]
GAL = ["nm-01", "nm-02", "nm-03", "nm-04"]
PRB = {"NM": ["nm-05", "nm-06"], "BG": ["bg-01", "bg-02"], "CL": ["cl-01", "cl-02"]}


def seqs():
    for d in sorted(glob(str(CASIA / "*/*/*"))):
        f = sorted(glob(d + "/*.png"))
        if f:
            yield tuple(d.replace("\\", "/").split("/")[-3:]), f


def align(img):
    ys, xs = np.where(img > 20)
    if not len(ys):
        return np.zeros((H, W), np.uint8)
    c = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = min(H / c.shape[0], W / c.shape[1])
    nh, nw = max(1, round(c.shape[0] * k)), max(1, round(c.shape[1] * k))
    out = np.zeros((H, W), np.uint8)
    out[H - nh:, (W - nw) // 2:(W - nw) // 2 + nw] = cv2.resize(c, (nw, nh), cv2.INTER_AREA)
    return out


def save(job):
    path, files = job
    buf = np.zeros((len(files), H, W), np.uint8)
    for i, f in enumerate(files):
        img = cv2.imread(f, 0)
        if img is not None:
            buf[i] = align(img)
    np.save(path, buf)


def main():
    s = list(seqs())
    print("subjects %d | sequences %d | frames %d"
          % (len({k[0] for k, _ in s}), len(s), sum(len(f) for _, f in s)))
    if "--check" in sys.argv:
        return

    PRE.mkdir(parents=True, exist_ok=True)
    with Pool(6) as p:
        p.map(save, [(str(PRE / ("%s_%s_%s.npy" % k)), f) for k, f in s], chunksize=8)
    with open(PRE / "manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([["subject", "sequence", "view"]] + [list(k) for k, _ in s])
    print("wrote", PRE)


if __name__ == "__main__":
    main()
