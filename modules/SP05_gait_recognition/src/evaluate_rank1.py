"""Rank-1 identification on CASIA-B.

    python modules/SP05_gait_recognition/src/evaluate_rank1.py
    python modules/SP05_gait_recognition/src/evaluate_rank1.py results/feats_gaitset.npy

With no argument, random features are evaluated (smoke test, ~2% Rank-1).
Feature files must be in manifest order ([13593, D]).
"""

import csv
import sys

import numpy as np

from preprocess_casia_b import GAL, PRE, PRB, TE, V


def keys():
    m = PRE / "manifest.csv"
    if not m.exists():
        raise SystemExit("missing %s\nset GAIT_DATA_DIR or run: "
                         "python modules/SP05_gait_recognition/src/preprocess_casia_b.py" % m)
    with open(m, newline="") as f:
        return [(r["subject"], r["sequence"], r["view"]) for r in csv.DictReader(f)]


def rank1(F, ks, exclude=True):
    i = {k: n for n, k in enumerate(ks)}
    gal = [k for k in ks if k[0] in TE and k[1] in GAL]
    out = {}
    for g, sq in PRB.items():
        out[g] = {}
        for v in V:
            G = [k for k in gal if k[2] != v] if exclude else gal
            P = [k for k in ks if k[0] in TE and k[1] in sq and k[2] == v]
            a, b = F[[i[k] for k in P]], F[[i[k] for k in G]]
            a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
            b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
            S = a @ b.T

            ids = sorted({k[0] for k in G})
            col = {s: n for n, s in enumerate(ids)}
            M = np.full((len(P), len(ids)), -9e9, np.float32)
            for j, k in enumerate(G):
                np.maximum(M[:, col[k[0]]], S[:, j], out=M[:, col[k[0]]])
            out[g][v] = (np.array(ids)[M.argmax(1)] == np.array([k[0] for k in P])).mean()
        out[g]["mean"] = np.mean(list(out[g].values()))
    return out


def table(r):
    print("cond |" + "".join("%7s" % v for v in V) + " |   mean")
    for g in PRB:
        print("%4s |" % g + "".join("%7.1f" % (100 * r[g].get(v, np.nan)) for v in V)
              + " | %6.2f" % (100 * r[g]["mean"]))


def main():
    ks = keys()
    F = (np.load(sys.argv[1]) if len(sys.argv) > 1
         else np.random.default_rng(0).normal(size=(len(ks), 128)).astype(np.float32))
    print("%d sequences | gallery %d" % (len(ks), len(TE) * 4 * 11))
    table(rank1(F, ks))


if __name__ == "__main__":
    main()
