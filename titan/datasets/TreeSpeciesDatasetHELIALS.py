"""Static fixed-input (Optech Titan: 7D) baseline data using the shared segment-ID manifest.

Legacy H5 split caches are deliberately not read: their validation membership
was derived from training and cannot represent the current evaluation protocol.
"""
import numpy as np
from torch.utils.data import Dataset

from .build import DATASETS
from utils.helials_split import SPECIES_NAMES
from utils.helials_benchmark_split import dataset_partition
from utils.local_fusion_data import SENSORS, SENSOR_ATTRIBUTES, INPUT_DIM

FEATURE_NAMES = ['x', 'y', 'z'] + [
    f'{attribute}_{wavelength}'
    for attribute in SENSOR_ATTRIBUTES
    for wavelength in SENSORS
] + ['return_number']


def normalize_pc_16d(points):
    points = np.asarray(points, dtype=np.float32).copy()
    xyz = points[:, :3]
    xyz -= xyz.mean(axis=0)
    radius = np.linalg.norm(xyz, axis=1).max()
    if radius > 0:
        xyz /= radius
    return points


@DATASETS.register_module()
class TreeSpeciesDatasetHELIALS(Dataset):
    """Lazily load static .npy data; membership and labels come from one manifest."""
    partition_loader = staticmethod(dataset_partition)

    def __init__(self, config):
        self.num_points = int(config.N_POINTS)
        self.partition = config.subset
        self.manifest, self.segment_ids, self.files, labels = self.partition_loader(config, '.npy')
        self.classes = list(SPECIES_NAMES)
        self.label = np.asarray(labels, dtype=np.int64)
        self.input_dim = INPUT_DIM
        if self.num_points < 1:
            raise ValueError('N_POINTS must be positive')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, item):
        points = np.load(self.files[item], allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != INPUT_DIM or len(points) < self.num_points:
            raise ValueError(f'{self.files[item]}: expected at least ({self.num_points}, {INPUT_DIM}), got {points.shape}')
        points = normalize_pc_16d(points[:self.num_points])
        return 'Titan', self.segment_ids[item], (points, int(self.label[item]))
