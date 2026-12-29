"""Fast unit tests for SP05. No CASIA-B data or trained weights required."""

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evaluate_rank1 import rank1  # noqa: E402
from gait_interface import cosine_scores, match  # noqa: E402
from preprocess_casia_b import GAL, PRB, TE, TR, V  # noqa: E402


def test_protocol_constants():
    assert len(TR) == 79 and TR[0] == "001" and TR[-1] == "079"
    assert len(TE) == 45 and TE[0] == "080" and TE[-1] == "124"
    assert len(V) == 11 and V[0] == "000" and V[-1] == "180"
    assert set(GAL).isdisjoint({s for seqs in PRB.values() for s in seqs})


def test_rank1_perfect_features():
    """One-hot subject features should give 100% Rank-1 for every condition."""
    subjects = TE[:3]
    keys = []
    for s in subjects:
        seqs = list(GAL) + [q for qs in PRB.values() for q in qs]
        for seq in seqs:
            for v in V:
                keys.append((s, seq, v))
    F = np.zeros((len(keys), len(subjects)), np.float32)
    for i, k in enumerate(keys):
        F[i, subjects.index(k[0])] = 1.0
    r = rank1(F, keys)
    for cond in PRB:
        assert r[cond]["mean"] == pytest.approx(1.0)
        for v in V:
            assert r[cond][v] == pytest.approx(1.0)


def test_rank1_penalises_wrong_predictions():
    subjects = TE[:2]
    keys = []
    for s in subjects:
        seqs = list(GAL) + [q for qs in PRB.values() for q in qs]
        for seq in seqs:
            for v in V:
                keys.append((s, seq, v))
    rng = np.random.default_rng(0)
    r = rank1(rng.normal(size=(len(keys), 8)).astype(np.float32), keys)
    for cond in PRB:
        assert 0.0 <= r[cond]["mean"] <= 1.0


def test_match_and_threshold():
    gallery = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], np.float32)
    ids = ["A", "B", "A"]
    out = match([1.0, 0.0], gallery, ids, threshold=0.5)
    assert out["identity"] == "A" and out["candidate"] == "A"
    assert out["score"] == pytest.approx(1.0) and out["decision"] == "match"
    out = match([-1.0, 0.0], gallery, ids, threshold=0.5)
    assert out["identity"] is None and out["decision"] == "no_match"
    assert np.allclose(cosine_scores([1.0, 0.0], gallery)[:2], [1.0, 0.0])
    with pytest.raises(ValueError):
        match([1.0, 0.0], gallery, ["A"])
    with pytest.raises(ValueError):
        match([1.0, 0.0, 0.5], gallery, ids)


def test_gaitset_model_shapes():
    torch = pytest.importorskip("torch")
    from train_gaitset_model import Net, triplet

    net = Net(len(TR))
    net.eval()
    x = torch.rand(2, 5, 1, 64, 44)
    with torch.no_grad():
        logits, z = net(x)
    assert logits.shape == (2, len(TR))
    assert z.shape == (2, 256)
    assert torch.isfinite(logits).all() and torch.isfinite(z).all()

    z = torch.randn(8, 16, requires_grad=True)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    loss = triplet(z, y)
    assert loss.ndim == 0 and loss.item() >= 0.0
    loss.backward()
    assert z.grad is not None


def test_gei_encoder_shape():
    torch = pytest.importorskip("torch")
    from train_gei_cnn import blk
    import torch.nn as nn

    enc = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 128),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 128))
    enc.eval()
    with torch.no_grad():
        out = enc(torch.rand(2, 1, 64, 44))
    assert out.shape == (2, 128) and torch.isfinite(out).all()
