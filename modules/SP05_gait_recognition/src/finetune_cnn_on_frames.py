"""Fine-tune the GEI CNN on individual silhouette frames.

    python modules/SP05_gait_recognition/src/finetune_cnn_on_frames.py

Old pipeline, stage 2: ~12 min CPU, writes results/cnn_frames.pt.
Run train_gei_cnn.py first. A frame-by-frame CNN -> LSTM needs features of
single frames, which are noisier and outside that domain: on their own they
score ~10% NM. This keeps the GEI weights and keeps training on 4 random
frames per sequence, so the encoder learns single frames without starting
from scratch. train_video_sequence_model.py picks the result up automatically.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from evaluate_rank1 import keys, rank1
from preprocess_casia_b import PRE, TE, TR
from train_gei_cnn import blk

OUT = Path(__file__).resolve().parent.parent / "results"


class Frames(Dataset):
    """T frames of one sequence, plus its subject index."""

    def __init__(self, ks, y, t, aug=False):
        self.ks, self.y, self.t, self.aug = ks, y, t, aug

    def __len__(self):
        return len(self.ks)

    def __getitem__(self, i):
        a = np.load(PRE / ("%s_%s_%s.npy" % self.ks[i]))
        if self.aug:
            idx = np.sort(np.random.choice(len(a), self.t, replace=len(a) < self.t))
        else:
            idx = np.linspace(0, len(a) - 1, self.t).round().astype(int)
        f = torch.from_numpy(a[idx]).float().div_(255)
        if self.aug and random.random() < 0.5:
            f = f.flip(2)                       # mirror the silhouette
        return f[:, None], int(self.y[i])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=4, help="frames per sequence per epoch")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--limit", type=int, default=0, help="debug: N training sequences")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    ks = keys()
    tr = [i for i, k in enumerate(ks) if k[0] in TR]
    te = [i for i, k in enumerate(ks) if k[0] in TE]
    if a.limit:
        tr = tr[:a.limit]
    y = {s: i for i, s in enumerate(TR)}

    net = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 128)).to(dev)
    w = OUT / "cnn_gei.pt"
    if not w.exists():
        raise SystemExit("missing %s\nrun first: "
                         "python modules/SP05_gait_recognition/src/train_gei_cnn.py" % w)
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)["encoder"])
    head = nn.Linear(128, len(TR)).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), a.lr, weight_decay=5e-4)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    ds = Frames([ks[i] for i in tr], [y[ks[i][0]] for i in tr], a.frames, aug=True)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True)
    for ep in range(a.epochs):
        net.train()
        tot = hit = n = 0
        for xb, yb in dl:
            b, t = xb.shape[:2]
            logit = head(net(xb.reshape(b * t, 1, *xb.shape[-2:]).to(dev)))
            yb = yb.repeat_interleave(t).to(dev)
            loss = ce(logit, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            hit += (logit.argmax(1) == yb).sum().item()
            n += len(yb)
        print("epoch %2d/%d | frame loss %.4f | frame acc %.1f%%"
              % (ep + 1, a.epochs, tot / n, 100 * hit / n))

    torch.save({"encoder": net.state_dict()}, OUT / "cnn_frames.pt")
    print("wrote", OUT / "cnn_frames.pt")

    # quick check: mean of 4 frames per test sequence -> cosine Rank-1
    net.eval()
    Z = []
    tk = [ks[i] for i in te]
    with torch.no_grad():
        for xb, _ in DataLoader(Frames(tk, [0] * len(tk), 4), batch_size=16):
            b, t = xb.shape[:2]
            z = net(xb.reshape(b * t, 1, *xb.shape[-2:]).to(dev))
            Z.append(z.reshape(b, t, -1).mean(1).cpu().numpy())
    Z = np.concatenate(Z)
    r = rank1(Z, tk)
    print("frame features, mean of 4 | NM %.2f | BG %.2f | CL %.2f"
          % (100 * r["NM"]["mean"], 100 * r["BG"]["mean"], 100 * r["CL"]["mean"]))


if __name__ == "__main__":
    main()
