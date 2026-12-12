"""Seed-dependent split/preprocessing, paper augmentation and class-weighted loss."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'preprocessing'))

pytest.importorskip('laspy')
import preprocess_paper_fixed as P  # noqa: E402
from datasets.data_transforms import PaperAugmentation16D  # noqa: E402
from utils.config import resolve_seed_placeholders  # noqa: E402
from utils.helials_benchmark_split import make_manifest  # noqa: E402
from backbonds.base_model import BasePointCloudModel  # noqa: E402


def records():
    rng = np.random.default_rng(0)
    out = {}
    for i in range(400):
        out[f'A_{i}'] = {'species_code': int(rng.integers(1, 10)), 'original_test_set_flag': int(i % 5 == 0)}
    return out


def test_split_changes_with_seed_but_test_set_does_not():
    a, b = make_manifest(records(), 0.05, 2), make_manifest(records(), 0.05, 4)
    assert a['splits']['test'] == b['splits']['test']
    assert a['splits']['val'] != b['splits']['val']
    assert a['counts'] == b['counts']
    assert make_manifest(records(), 0.05, 2) == a


def test_seed_placeholders():
    cfg = {'dataset': {'train': {'_base_': {'seed': '{seed}', 'SPLIT_PATH': 'x_seed{seed}.json'}}}, 'n': [1, '{seed}']}
    out = resolve_seed_placeholders(cfg, 8)
    assert out.dataset.train._base_.seed == 8
    assert out.dataset.train._base_.SPLIT_PATH == 'x_seed8.json'
    assert out.n == [1, 8]
    with pytest.raises(ValueError):
        resolve_seed_placeholders(cfg, None)


def test_titan_has_no_missing_codes_and_keeps_vegetation_only():
    attrs = {'intensity': np.array([0., 65535., 96.])}
    out = P.mark_missing(dict(attrs))
    assert np.array_equal(out['intensity'], attrs['intensity'])  # every own-channel value is a measurement
    xyz = np.arange(15, dtype=float).reshape(5, 3)
    cls = np.array([2, 5, 6, 7, 5])                                # ground, veg, building, noise, veg
    kept, a = P.remove_noise_and_ground(xyz, {'c': cls}, cls)
    assert np.array_equal(a['c'], [5, 5]) and len(kept) == 2


def test_transfer_uses_nearest_valid_neighbour_within_radius():
    xyz = np.array([[0, 0, 0], [0.05, 0, 0], [0.10, 0, 0], [5, 5, 5]], dtype=float)
    attrs = {'user_data': np.array([1, 2, 2, 1]),
             'intensity': np.array([10., 20., 30., 40.])}
    out = P.transfer_attributes(xyz, attrs, radius=0.2, neighbours=8)  # (N, scanner, attribute)
    assert out.shape == (4, 3, 1)
    assert out[0, 1, 0] == 20          # nearest 1064 nm point
    assert np.isnan(out[3, 1, 0])      # nothing within 0.2 m
    attrs['intensity'] = np.array([10., np.nan, 30., 40.])
    assert P.transfer_attributes(xyz, attrs, radius=0.2, neighbours=8)[0, 1, 0] == 30  # next valid one
    attrs['intensity'] = np.array([10., 20., 30., 40.])
    assert out[1, 0, 0] == 10 and out[2, 1, 0] == 30  # own values kept


def test_sampling_is_seed_dependent_and_reproducible():
    xyz = np.random.default_rng(0).normal(size=(500, 3))
    a = P.sample_indices(xyz, 64, P.tree_rng(2, 'A_1'), P.cpu_fps)
    assert np.array_equal(a, P.sample_indices(xyz, 64, P.tree_rng(2, 'A_1'), P.cpu_fps))
    assert not np.array_equal(a, P.sample_indices(xyz, 64, P.tree_rng(4, 'A_1'), P.cpu_fps))
    small = P.sample_indices(xyz[:10], 64, P.tree_rng(2, 'A_1'), P.cpu_fps)
    assert len(small) == 64 and set(small) == set(range(10))


def test_paper_augmentation_leaves_return_number():
    torch.manual_seed(0)
    points = torch.rand(4, 128, 7)
    out = PaperAugmentation16D()(points)
    assert out.shape == points.shape
    assert torch.equal(out[..., 6], points[..., 6])
    assert not torch.equal(out[..., :3], points[..., :3])
    assert not torch.equal(out[..., 3:6], points[..., 3:6])
    assert torch.equal(points, points.clone())  # input not modified in place


class Tiny(BasePointCloudModel):
    def forward(self, x):
        return x


def test_class_weighted_loss():
    model = Tiny(type('C', (), {'num_classes': 3, 'label_smoothing': 0.0})())
    pred, gt = torch.randn(6, 3), torch.tensor([0, 1, 2, 0, 1, 2])
    plain, _ = model.get_loss_acc(pred, gt)
    assert torch.isclose(plain, torch.nn.functional.cross_entropy(pred, gt))
    model.class_weights = torch.tensor([1.0, 2.0, 3.0])
    weighted, _ = model.get_loss_acc(pred, gt)
    assert torch.isclose(weighted, torch.nn.functional.cross_entropy(pred, gt, weight=model.class_weights))


def test_points_split_across_scanners():
    assert P.split_points(2048) == [683, 683, 682]
    assert sum(P.split_points(3072)) == 3072


def test_sensor_pools_masks_and_absent_scanner():
    rng = np.random.default_rng(0)
    n = 900
    data = {'xyz': rng.normal(size=(n, 3)).astype(np.float32), 'feats': rng.random((n, 3)),
            'return_number': np.ones(n, dtype=np.float32),
            'scanner': np.array([1] * 700 + [2] * 200, dtype=np.int8)}  # no 532 nm points
    stats = {name: dict(p_low=0.0, p_high=1.0, median=0.5) for name in P.ATTR_NAMES[:-1]}
    out = P.build_sensor_sample(data, stats, [300, 300, 300], P.tree_rng(2, 'A_1'), P.cpu_fps)
    assert out['sensor_1550_origin'].sum() == 300                      # downsampled real points
    real = out['sensor_1064_xyz'][out['sensor_1064_origin'][:, 0] > 0]
    assert len(real) == 200 and len(np.unique(real, axis=0)) == 200    # repeats are masked out
    assert out['sensor_532_origin'].sum() == 0                         # absent scanner
    assert np.allclose(out['sensor_532_feats'], 0.5)                   # training median
    again = P.build_sensor_sample(data, stats, [300, 300, 300], P.tree_rng(2, 'A_1'), P.cpu_fps)
    assert all(np.array_equal(out[k], again[k]) for k in out)


def test_coordinate_only_augmentation():
    points = torch.rand(2, 64, 7)
    out = PaperAugmentation16D(attr_slice=None)(points)
    assert torch.equal(out[..., 3:], points[..., 3:])
    assert not torch.equal(out[..., :3], points[..., :3])



def test_class_weights_reach_the_loss_for_fixed_and_fusion_models():
    """Weighted configs must give weighted cross-entropy for every backbone, fixed and fusion (audit F01)."""
    from types import SimpleNamespace
    from easydict import EasyDict
    from utils.training_options import apply_class_weights
    import backbonds  # noqa: F401  (registers models)
    from backbonds.base_model import BasePointCloudModel

    class Inner(torch.nn.Module):
        def forward(self, x): return x

    class Outer(BasePointCloudModel):  # like PointTransformer: owns the loss, has an internal `backbone`
        def __init__(self, config):
            super().__init__(config)
            self.backbone = Inner()
        def forward(self, x): return x

    class Wrapper(torch.nn.Module):  # like BackboneWithFusion: delegates the loss to its classifier
        def __init__(self, config):
            super().__init__(); self.fusion = torch.nn.Identity(); self.backbone = Outer(config)
        def get_loss_acc(self, pred, gt): return self.backbone.get_loss_acc(pred, gt)

    labels = np.repeat(np.arange(3), [30, 10, 5])
    cfg = EasyDict(model=EasyDict(num_classes=3, label_smoothing=0.0, class_weights='inverse_frequency'))
    weight = torch.tensor(len(labels) / (3 * np.bincount(labels)), dtype=torch.float32)
    pred, gt = torch.randn(6, 3), torch.tensor([0, 1, 2, 0, 1, 2])
    expected = torch.nn.functional.cross_entropy(pred, gt, weight=weight)
    for model in (Outer(cfg.model), Wrapper(cfg.model)):
        apply_class_weights(model, cfg, SimpleNamespace(label=labels))
        loss, _ = model.get_loss_acc(pred, gt)
        assert torch.isclose(loss, expected), type(model).__name__


def test_pointnet_feature_transform_regularizer_is_active():
    """Audit F05: the orthogonality penalty must be non-zero in training and absent in evaluation."""
    from easydict import EasyDict
    from backbonds.pointnet.pointnet import PointNet
    torch.manual_seed(0)
    model = PointNet(EasyDict(num_classes=9, channels_input=7, label_smoothing=0.0, emb_dims=64,
                              dropout=0.0, feature_transform=True)).train()
    x, y = torch.rand(4, 128, 7), torch.randint(0, 9, (4,))
    out = model(x)
    loss, _ = model.get_loss_acc(out, y)
    assert float(loss - torch.nn.functional.cross_entropy(out, y)) > 0
    model.eval()
    out = model(x)
    loss, _ = model.get_loss_acc(out, y)
    assert torch.isclose(loss, torch.nn.functional.cross_entropy(out, y))

