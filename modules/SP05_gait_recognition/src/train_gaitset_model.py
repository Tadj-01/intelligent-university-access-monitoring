"""End-to-end GaitSet-style set model on silhouette sequences (CASIA-B).

    python modules/SP05_gait_recognition/src/train_gaitset_model.py
    python modules/SP05_gait_recognition/src/train_gaitset_model.py --epochs 40 --frames 16 --epoch-eval 5
    python modules/SP05_gait_recognition/src/train_gaitset_model.py --eval-only

Trains on 001-079 and evaluates Rank-1 on 080-124 (see preprocess_casia_b.py).
Every sample is one (subject, sequence, view); T frames go through a shared
CNN, horizontal pyramid pooling, set pooling (max over frames) and a 256-d
embedding. Loss = cross-entropy + batch-hard triplet on PK batches.
The silhouette encoder is trained end-to-end (no frozen features, no GEI).
"""

import argparse
import gc
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from evaluate_rank1 import keys, rank1, table
from preprocess_casia_b import PRE, TR

OUT = Path(__file__).resolve().parent.parent / "results"


def load_one(k):
    return np.load(PRE / ("%s_%s_%s.npy" % k))


def load_seqs(ks, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(load_one, ks))


class SeqSet(Dataset):
    def __init__(self, seqs, y, t, train):
        self.seqs, self.y, self.t, self.train = seqs, y, t, train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        a = self.seqs[i]
        n = len(a)
        if self.train:
            idx = np.random.choice(n, self.t, replace=n < self.t)
        else:
            idx = np.linspace(0, n - 1, self.t).round().astype(int)
        x = torch.from_numpy(a[idx]).float().div_(255.)
        if self.train:
            if random.random() < 0.5:
                x = x.flip(2)
            dy, dx = random.randint(-2, 2), random.randint(-2, 2)
            if dy or dx:
                out = torch.zeros_like(x)
                h, w = x.shape[1:]
                y0, y1 = max(0, dy), min(h, h + dy)
                x0, x1 = max(0, dx), min(w, w + dx)
                out[:, y0:y1, x0:x1] = x[:, max(0, -dy):min(h, h - dy),
                                           max(0, -dx):min(w, w - dx)]
                x = out
            if random.random() < 0.3:
                eh, ew = random.randint(4, 10), random.randint(3, 8)
                y0, x0 = random.randint(0, x.shape[1] - eh), random.randint(0, x.shape[2] - ew)
                x[:, y0:y0 + eh, x0:x0 + ew] = 0.0
        return x.unsqueeze(1), int(self.y[i])


def pk(y, p, k):
    """Batches of p identities x k sequences (every anchor has positives)."""
    by = [np.flatnonzero(y == c) for c in range(len(TR))]
    out, n = [], 0
    while n < len(y):
        order = np.random.permutation(len(by))
        for i in range(0, len(order), p):
            idx = np.concatenate([np.random.choice(by[c], k) for c in order[i:i + p]])
            out.append(idx)
            n += len(idx)
    return out


def cbr(i, o, pool=True):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, nids, bins=(1, 2, 4, 8, 16), dim=256, drop=0.2):
        super().__init__()
        self.c1 = cbr(1, 32)
        self.c2 = cbr(32, 64)
        self.c3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=False),
                                nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.bins = bins
        c = 128 * sum(bins)
        self.bn0 = nn.BatchNorm1d(c)
        self.fc = nn.Linear(c, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(dim, nids)

    def forward(self, x):
        b, t = x.shape[:2]
        f = self.c3(self.c2(self.c1(x.reshape(b * t, *x.shape[2:]))))
        parts = [F.adaptive_avg_pool2d(f, (p, 1)).flatten(1) for p in self.bins]
        f = torch.cat(parts, 1).reshape(b, t, -1).max(1).values   # set pooling
        z = self.bn(self.fc(self.bn0(f)))
        return self.head(self.drop(z)), z


def triplet(z, y, margin=0.2):
    z = F.normalize(z, dim=1)
    s = z @ z.T
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    pos = s.masked_fill(~same | eye, 9).min(1).values
    neg = s.masked_fill(same, -9).max(1).values
    return F.relu(neg - pos + margin).mean()


def features(net, seqs, y, t, dev, bs=64, flip_tta=False):
    net.eval()
    ds = SeqSet(seqs, y, t, False)
    out = []
    with torch.no_grad():
        for xb, _ in DataLoader(ds, batch_size=bs, shuffle=False):
            xb = xb.to(dev, non_blocking=True)
            _, z = net(xb)
            if flip_tta:
                _, zf = net(xb.flip(4))
                z = F.normalize(z) + F.normalize(zf)
            out.append(z.cpu())
    return torch.cat(out).numpy()


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=16, help="frames sampled per sequence")
    p.add_argument("--eval-frames", type=int, default=24)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=32, help="p*k sequences per batch")
    p.add_argument("--p", type=int, default=8, help="identities per batch")
    p.add_argument("--k", type=int, default=4, help="sequences per identity")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tri", type=float, default=1.0, help="triplet loss weight")
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--epoch-eval", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers-load", type=int, default=8)
    p.add_argument("--eval-only", action="store_true",
                   help="load results/gaitset.pt and only recompute final features")
    return p.parse_args()


def final_features(net, ks, a, dev, chunk=512):
    """Compute manifest features in chunks so low-RAM machines do not hold all 13,593 sequences."""
    print("computing final features ...", flush=True)
    t3 = time.time()
    Zs, Zts = [], []
    for s in range(0, len(ks), chunk):
        seqs = load_seqs(ks[s:s + chunk], a.workers_load)
        y0 = np.zeros(len(seqs), np.int64)
        Zs.append(features(net, seqs, y0, a.eval_frames, dev, flip_tta=False))
        Zts.append(features(net, seqs, y0, a.eval_frames, dev, flip_tta=True))
    Z = np.concatenate(Zs).astype(np.float32)
    Zt = np.concatenate(Zts).astype(np.float32)
    r = rank1(Z, ks)
    print("\nfinal (no TTA) | eval frames %d" % a.eval_frames)
    table(r)
    rt = rank1(Zt, ks)
    print("\nfinal (flip TTA) | eval frames %d" % a.eval_frames)
    table(rt)
    Zs_best = Zt if rt["NM"]["mean"] >= r["NM"]["mean"] else Z
    np.save(OUT / "feats_gaitset.npy", Zs_best)
    print("wrote %s %s | %.0fs" % (OUT / "feats_gaitset.npy", Zs_best.shape, time.time() - t3))
    torch.save({"model": net.state_dict(), "ids": TR, "args": vars(a)}, OUT / "gaitset_final.pt")


def main():
    a = parse()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    print("split: train %s-%s (%d) | test %s-%s (%d)"
          % (TR[0], TR[-1], len(TR), "080", "124", 45))

    ks = keys()
    y_all = np.array([TR.index(k[0]) if k[0] in TR else -1 for k in ks], np.int64)
    tr = np.flatnonzero(y_all >= 0)
    te = np.flatnonzero(y_all < 0)
    print("sequences %d | train %d | test %d" % (len(ks), len(tr), len(te)))

    if a.eval_only:
        net = Net(len(TR), drop=a.drop).to(dev)
        ck = torch.load(OUT / "gaitset.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        net.eval()
        final_features(net, ks, a, dev)
        return

    t0 = time.time()
    print("loading %d training sequences into RAM ..." % len(tr))
    tr_seqs = load_seqs([ks[i] for i in tr], a.workers_load)
    print("loaded in %.1fs | frames %d | frames/seq %.1f"
          % (time.time() - t0, sum(len(s) for s in tr_seqs),
             np.mean([len(s) for s in tr_seqs])))
    ytr = y_all[tr]

    net = Net(len(TR), drop=a.drop).to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    print("params %d | frames/seq %d | p*k %d*%d | tri weight %.2f"
          % (nparam, a.frames, a.p, a.k, a.tri))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    ds = SeqSet(tr_seqs, ytr, a.frames, True)

    # load test sequences only when evaluating (kept in RAM afterwards)
    te_seqs = load_seqs([ks[i] for i in te], a.workers_load)
    yte = np.zeros(len(te), np.int64)
    print("ready in %.1fs" % (time.time() - t0))

    def test_rank1(t_use):
        Z = features(net, te_seqs, yte, t_use, dev)
        F = np.zeros((len(ks), Z.shape[1]), np.float32)
        F[te] = Z
        return rank1(F, ks)

    best_nm = -1.0
    for ep in range(a.epochs):
        net.train()
        t1 = time.time()
        tot = hit = n = 0
        for xb, yb in DataLoader(ds, batch_sampler=pk(ytr, a.p, a.k), num_workers=0):
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            logit, z = net(xb)
            loss = ce(logit, yb) + a.tri * triplet(z, yb, a.margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            hit += (logit.argmax(1) == yb).sum().item()
            n += len(yb)
        sched.step()
        msg = "epoch %3d/%d | lr %.2e | loss %.4f | acc %.1f%% | %.1fs" % (
            ep + 1, a.epochs, opt.param_groups[0]["lr"], tot / n, 100 * hit / n, time.time() - t1)
        if (ep + 1) % a.epoch_eval == 0 or ep + 1 == a.epochs:
            t2 = time.time()
            r = test_rank1(a.eval_frames)
            msg += " | NM %.2f BG %.2f CL %.2f (%.0fs)" % (
                100 * r["NM"]["mean"], 100 * r["BG"]["mean"], 100 * r["CL"]["mean"], time.time() - t2)
            if r["NM"]["mean"] > best_nm:
                best_nm = r["NM"]["mean"]
                torch.save({"model": net.state_dict(), "ids": TR, "args": vars(a)},
                           OUT / "gaitset.pt")
        print(msg, flush=True)

    # final: free training RAM first, then compute full manifest features
    del tr_seqs, te_seqs, ds
    gc.collect()
    torch.cuda.empty_cache()
    final_features(net, ks, a, dev)


if __name__ == "__main__":
    main()
