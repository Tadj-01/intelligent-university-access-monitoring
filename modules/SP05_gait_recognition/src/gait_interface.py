"""Runtime interface for SP05 (e.g. for SP03 tracks / SP15 integration).

Input : aligned silhouette sequence [T, 64, 44] (uint8 0..255 or float 0..1),
        as produced by preprocess_casia_b.align() for each person crop.
Output: L2-normalised 256-d gait embedding, then a match decision against a
        gallery of enrolled embeddings.

    from gait_interface import GaitRecognizer, match
    rec = GaitRecognizer("modules/SP05_gait_recognition/results/gaitset.pt")
    q = rec.embed(frames)                      # [T, 64, 44] -> [256]
    match(q, gallery, gallery_ids, threshold=0.5)
    # {"identity": "080" or None, "candidate": "080",
    #  "score": 0.87, "decision": "match" | "no_match"}

The decision threshold is NOT calibrated yet: tune it on a validation set of
enrolled vs. non-enrolled subjects before relying on it for access control.
"""

from pathlib import Path

import numpy as np


def cosine_scores(embedding, gallery):
    """Cosine similarity between one query vector and a [N, D] gallery."""
    q = np.asarray(embedding, np.float32).ravel()
    q = q / (np.linalg.norm(q) + 1e-9)
    g = np.asarray(gallery, np.float32)
    if g.ndim != 2 or g.shape[1] != q.shape[0]:
        raise ValueError("gallery must be [N, %d], got %s" % (q.shape[0], g.shape))
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)
    return (g @ q).astype(np.float32)


def match(embedding, gallery, gallery_ids, threshold=0.5):
    """Best gallery identity by max cosine similarity and a thresholded decision."""
    g = np.asarray(gallery, np.float32)
    if g.ndim != 2 or len(g) == 0:
        raise ValueError("gallery must be a non-empty [N, D] array")
    if len(gallery_ids) != len(g):
        raise ValueError("gallery_ids and gallery must have the same length")
    scores = cosine_scores(embedding, g)
    best = {}
    for sid, s in zip(gallery_ids, scores):
        best[sid] = max(best.get(sid, -np.inf), float(s))
    candidate = max(best, key=best.get)
    score = best[candidate]
    ok = score >= threshold
    return {
        "identity": candidate if ok else None,
        "candidate": candidate,
        "score": score,
        "decision": "match" if ok else "no_match",
    }


class GaitRecognizer:
    """Load a trained GaitSet-style checkpoint and embed silhouette sequences."""

    def __init__(self, checkpoint, device="cpu"):
        import torch

        from preprocess_casia_b import TR
        from train_gaitset_model import Net

        ck = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.ids = list(ck.get("ids", TR))
        self.net = Net(len(self.ids), drop=0.0)
        self.net.load_state_dict(ck["model"])
        self.net.to(device).eval()
        self.torch, self.device = torch, device

    def embed(self, frames, n=24):
        """[T, 64, 44] silhouette sequence -> L2-normalised [256] float32."""
        a = np.asarray(frames)
        if a.ndim != 3 or a.shape[1:] != (64, 44) or len(a) == 0:
            raise ValueError("frames must be [T, 64, 44] with T > 0, got %s" % (a.shape,))
        idx = np.linspace(0, len(a) - 1, n).round().astype(int)
        x = a[idx].astype(np.float32)
        if x.max() > 1.0:
            x = x / 255.0
        x = self.torch.from_numpy(x)[None, :, None].to(self.device)
        with self.torch.no_grad():
            _, z = self.net(x)
        z = z[0].cpu().numpy().astype(np.float32)
        return z / (np.linalg.norm(z) + 1e-9)
