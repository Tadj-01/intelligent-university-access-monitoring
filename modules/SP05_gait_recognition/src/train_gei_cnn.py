"""Small CNN on GEIs: train on TR (001-079), evaluate Rank-1 on TE (080-124).

    python modules/SP05_gait_recognition/src/train_gei_cnn.py

CPU is fine (~2 min). A CUDA build of torch makes it faster.
Old pipeline, stage 1: writes results/feats_cnn.npy and results/cnn_gei.pt.
"""

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from evaluate_rank1 import keys, rank1, table
from preprocess_casia_b import PRE, TR

EPOCHS, BATCH = 20, 128
OUT = Path(__file__).resolve().parent.parent / "results"


def load(k):
    return np.load(str(PRE / ("%s_%s_%s.npy" % k))).mean(0, dtype=np.float32)


def blk(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    ks = keys()
    with Pool(6) as p:
        X = np.stack(p.map(load, ks, chunksize=16))
    X = torch.from_numpy(X / 255)[:, None]

    tr = [n for n, k in enumerate(ks) if k[0] in TR]
    ids = {s: i for i, s in enumerate(TR)}
    y = torch.tensor([ids[ks[n][0]] for n in tr])
    Xtr = X[tr]
    print("train samples %d | identities %d | input %s" % (len(tr), len(ids), tuple(X.shape[1:])))

    net = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 128)).to(dev)
    head = nn.Linear(128, len(TR)).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), 1e-3)
    ce = nn.CrossEntropyLoss()

    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(tr))
        tot = 0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:          # BatchNorm cannot train on a single sample
                continue
            loss = ce(head(net(Xtr[b].to(dev))), y[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        print("epoch %2d/%d | loss %.4f" % (ep + 1, EPOCHS, tot / len(perm)))

    net.eval()
    with torch.no_grad():
        F = torch.cat([net(X[i:i + 512].to(dev)).cpu() for i in range(0, len(X), 512)]).numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "feats_cnn.npy", F)
    torch.save({"encoder": net.state_dict(), "ids": ids}, OUT / "cnn_gei.pt")
    table(rank1(F, ks))


if __name__ == "__main__":
    main()
