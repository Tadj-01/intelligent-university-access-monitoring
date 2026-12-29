"""Rank-1 for every results/feats_*.npy, one after another.

    python modules/SP05_gait_recognition/src/show_results.py

Each file must be [13593, D] in manifest order (what all trainers write).
Identical files are reported once. A short summary is printed at the end.
"""

from pathlib import Path

import numpy as np

from evaluate_rank1 import keys, rank1, table

OUT = Path(__file__).resolve().parent.parent / "results"

ks = keys()
rows, seen = [], {}
for f in sorted(OUT.glob("feats_*.npy")):
    F = np.load(f)
    if F.ndim != 2 or F.shape[0] != len(ks):
        print("skip %s %s" % (f.name, F.shape))
        continue
    h = hash(F.tobytes())
    if h in seen:
        print("%-22s same as %s" % (f.name, seen[h]))
        continue
    seen[h] = f.name
    r = rank1(F, ks)
    print("\n%s" % f.name)
    table(r)
    rows.append((f.name, 100 * r["NM"]["mean"], 100 * r["BG"]["mean"], 100 * r["CL"]["mean"]))

print("\n%-24s %6s %6s %6s" % ("file", "NM", "BG", "CL"))
for n, a, b, c in sorted(rows, key=lambda t: -t[1]):
    print("%-24s %6.2f %6.2f %6.2f" % (n, a, b, c))
