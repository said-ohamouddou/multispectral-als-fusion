"""PointTransformer kNN must never use missing (-1) neighbours (Optech Titan: 2048 points -> 8 in enc5)."""
import pytest
import torch
from easydict import EasyDict

pointops = pytest.importorskip('pointops')
if not torch.cuda.is_available():
    pytest.skip('PointTransformer needs CUDA pointops', allow_module_level=True)

import backbonds.pointtransformer.utils as ptu  # noqa: E402
from backbonds.pointtransformer.pointtransformer import PointTransformer  # noqa: E402


def model():
    torch.manual_seed(0)
    return PointTransformer(EasyDict(num_classes=9, channels_input=7, label_smoothing=0.0)).cuda().eval()


def record_missing(monkeypatch):
    seen = []
    original = pointops.knn_query_and_group

    def wrapped(*args, **kwargs):
        out, idx = original(*args, **kwargs)
        seen.append(int((idx < 0).sum()))
        return out, idx
    monkeypatch.setattr(ptu.pointops, 'knn_query_and_group', wrapped)
    return seen


def test_titan_size_uses_no_missing_neighbours(monkeypatch):
    m = model()
    x = torch.rand(2, 2048, 7, device='cuda')
    seen = record_missing(monkeypatch)
    with torch.no_grad():
        out = m(x)
    assert out.shape == (2, 9) and torch.isfinite(out).all()
    assert seen and sum(seen) == 0
    # Without the cap the last stage (8 points, nsample 16) would group phantom neighbours.
    seen.clear()
    monkeypatch.setattr(ptu, 'available_neighbours', lambda nsample, offset: nsample)
    with torch.no_grad():
        m(x)
    assert sum(seen) > 0


def test_cap_is_a_no_op_when_clouds_are_large_enough(monkeypatch):
    m = model()
    x = torch.rand(2, 4096, 7, device='cuda')          # enc5 keeps 16 points = nsample
    with torch.no_grad():
        capped = m(x)
        monkeypatch.setattr(ptu, 'available_neighbours', lambda nsample, offset: nsample)
        original = m(x)
    torch.testing.assert_close(capped, original, rtol=0, atol=0)


def test_tree_prediction_does_not_depend_on_batch_mates():
    m = model()
    a, b = torch.rand(1, 2048, 7, device='cuda'), torch.rand(1, 2048, 7, device='cuda')
    with torch.no_grad():
        alone = m(a)
        together = m(torch.cat([a, b]))[:1]
    torch.testing.assert_close(alone, together, rtol=1e-4, atol=1e-5)
