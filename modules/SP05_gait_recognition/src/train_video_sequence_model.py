"""Silhouette frames -> frozen pretrained CNN -> LSTM -> Transformer -> Rank-1.

    python modules/SP05_gait_recognition/src/train_gei_cnn.py               # once: cnn_gei.pt
    python modules/SP05_gait_recognition/src/finetune_cnn_on_frames.py      # optional, better
    python modules/SP05_gait_recognition/src/train_video_sequence_model.py  # sequence model
    python modules/SP05_gait_recognition/src/train_video_sequence_model.py --epochs 10

Old pipeline, stage 3: writes results/feats_video.npy and results/video_seq.pt.

One sample is the silhouette frames of one (subject, sequence, view). T evenly
spaced frames go through the pretrained CNN one at a time, weights frozen,
giving T vectors of 128 numbers. That sequence goes through BiLSTM ->
Transformer -> attention pooling -> 79 identities. Features are written to
results/feats_video.npy in manifest order, so
`python modules/SP05_gait_recognition/src/evaluate_rank1.py results/feats_video.npy`
works. The loss is
cross-entropy, plus an optional batch-hard triplet on the pooled embedding
(`--tri`), because Rank-1 compares sequences directly.

`encoder()` prefers cnn_frames.pt (finetune_cnn_on_frames.py), because a CNN
trained on GEIs scores only ~10% on single frames. Cached features are named
after the encoder, so changing it never silently reuses the old cache. Only the
sequence model is trained here; augmentation is random frame dropout because
the CNN features are cached on disk.
"""

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from evaluate_rank1 import keys, rank1, table
from preprocess_casia_b import PRE, TR
from train_gei_cnn import blk

warnings.filterwarnings("ignore", message="TypedStorage is deprecated.*")

D, HEADS = 128, 4
OUT = Path(__file__).resolve().parent.parent / "results"


def stack(k, t):
    """T evenly spaced frames of one sequence -> [T, 64, 44] in 0..1."""
    a = np.load(PRE / ("%s_%s_%s.npy" % k))         # [frames, 64, 44] uint8
    idx = np.linspace(0, len(a) - 1, t).round().astype(int)
    return torch.from_numpy(a[idx]).float().div_(255)


class FrameSet(Dataset):
    def __init__(self, ks, t):
        self.ks, self.t = ks, t

    def __len__(self):
        return len(self.ks)

    def __getitem__(self, i):
        return stack(self.ks[i], self.t)[:, None]    # [T, 1, 64, 44]


class SeqSet(Dataset):
    """Cached [T, 128] frame features -> one sequence sample."""

    def __init__(self, f, y, train, mask):
        self.f, self.y, self.train, self.mask = f, y, train, mask

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.f[i])
        if self.train and self.mask:
            x = x * (torch.rand(x.shape[0]) > self.mask)[:, None]   # frame dropout
        return x, int(self.y[i])


def pk(y, p, k):
    """Batches of p identities x k sequences, so every anchor has positives."""
    by = [np.flatnonzero(y == c) for c in range(len(TR))]
    out, n = [], 0
    while n < len(y):                            # ~one pass over the training set
        order = np.random.permutation(len(by))
        for i in range(0, len(order), p):
            idx = np.concatenate([np.random.choice(by[c], k) for c in order[i:i + p]])
            out.append(idx)
            n += len(idx)
    return out


def triplet(z, y, margin=0.3):
    """Batch-hard triplet on cosine similarity: closest other id vs farthest same id."""
    s = nn.functional.normalize(z) @ nn.functional.normalize(z).T
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    pos = s.masked_fill(~same | eye, 9).min(1).values     # farthest same-person
    neg = s.masked_fill(same, -9).max(1).values           # closest other person
    return torch.relu(neg - pos + margin).mean()


class Net(nn.Module):
    def __init__(self, nids, drop=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D))
        self.lstm = nn.LSTM(D, D // 2, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            D, HEADS, 4 * D, 0.1, batch_first=True, norm_first=True), 2,
            enable_nested_tensor=False)
        self.att = nn.Linear(D, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(D, nids))

    def forward(self, x):
        h = self.tf(self.lstm(self.inp(x))[0])
        z = (h * self.att(h).softmax(1)).sum(1)     # attention pooling
        return self.head(z), z


def encoder():
    """Frozen pretrained CNN, one frame in -> 128 numbers out.

    Prefers cnn_frames.pt (finetune_cnn_on_frames.py: single frames) over
    cnn_gei.pt (train_gei_cnn.py: trained on GEIs). Tag names the cache.
    """
    for name, tag in (("cnn_frames.pt", "_ft"), ("cnn_gei.pt", "")):
        f = OUT / name
        if f.exists():
            print("encoder:", name)
            break
    else:
        raise SystemExit("missing %s\nrun first: "
                         "python modules/SP05_gait_recognition/src/train_gei_cnn.py" % (OUT / "cnn_gei.pt"))
    net = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 128))
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["encoder"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, tag


def cnn_features(enc, ks, t, tag, dev):
    """[N, T, 128] frame embeddings, cached per encoder and T (rows are sequence-major)."""
    f = OUT / ("frames_cnn_%d%s.npy" % (t, tag))
    if f.exists():
        print("using cached", f.name)
    else:
        out = []
        with torch.no_grad():
            for i, xb in enumerate(DataLoader(FrameSet(ks, t), batch_size=16)):
                b, tt = xb.shape[:2]
                out.append(enc(xb.reshape(b * tt, 1, *xb.shape[-2:]).to(dev)).cpu())
                if (i + 1) % 100 == 0:
                    print("  cnn %d/%d sequences" % (i + 1, len(ks)))
        F = torch.cat(out).numpy().astype(np.float32).reshape(len(ks), t, -1)
        np.save(f, F)
        print("cached", f, F.shape)
    return np.load(f).reshape(len(ks), t, -1)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=16, help="frames sampled per sequence")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--mask", type=float, default=0.1, help="frame dropout while training")
    p.add_argument("--tri", type=float, default=0.0, help="triplet loss weight (0 = off, 0.5 adds it)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    if not 2 <= a.frames <= 64:
        raise SystemExit("--frames must be 2..64")

    ks = keys()
    enc, tag = encoder()
    F = cnn_features(enc.to(dev), ks, a.frames, tag, dev)
    y = np.array([TR.index(k[0]) if k[0] in TR else -1 for k in ks], np.int64)
    tr = y >= 0
    print("sequences %d | train %d | identities %d | frames/seq %d"
          % (len(ks), tr.sum(), len(TR), a.frames))

    net = Net(len(TR), a.drop).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    Ftr, ytr = F[tr], y[tr]
    p, k = max(2, a.batch // 4), 4

    for ep in range(a.epochs):
        net.train()
        tot, hit, n = 0.0, 0, 0
        for xb, yb in DataLoader(SeqSet(Ftr, ytr, True, a.mask), batch_sampler=pk(ytr, p, k)):
            xb, yb = xb.to(dev), yb.to(dev)
            logit, z = net(xb)
            loss = ce(logit, yb) + a.tri * triplet(z, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            hit += (logit.argmax(1) == yb).sum().item()
            n += len(yb)
        sched.step()
        print("epoch %3d/%d | loss %.4f | acc %.1f%%"
              % (ep + 1, a.epochs, tot / n, 100 * hit / n))

    net.eval()
    z = []
    with torch.no_grad():
        for i in range(0, len(F), 512):
            z.append(net(torch.from_numpy(F[i:i + 512]).to(dev))[1].cpu().numpy())
    Z = np.concatenate(z)
    np.save(OUT / "feats_video.npy", Z)
    print("wrote %s %s" % (OUT / "feats_video.npy", Z.shape))
    table(rank1(Z, ks))


if __name__ == "__main__":
    main()
