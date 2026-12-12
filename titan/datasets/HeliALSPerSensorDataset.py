"""Per-sensor HeliALS fusion inputs using the same manifest as static baselines."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .build import DATASETS
from utils.helials_split import SPECIES_NAMES
from utils.helials_benchmark_split import dataset_partition
from utils.local_fusion_data import SENSORS, N_ATTRIBUTES


@DATASETS.register_module()
class HeliALSPerSensorDataset(Dataset):
    partition_loader = staticmethod(dataset_partition)

    def __init__(self, config):
        self.subset = config.subset
        self.npoints = int(getattr(config, 'N_POINTS', 1024))
        self.manifest, self.segment_ids, self.files, labels = self.partition_loader(config, '.npz')
        self.classes = list(SPECIES_NAMES)
        self.label = np.asarray(labels, dtype=np.int64)
        self.label_map = dict(zip(self.segment_ids, labels))
        if self.npoints < 1:
            raise ValueError('N_POINTS must be positive')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        sample = {}
        with np.load(self.files[idx], allow_pickle=False) as data:
            for sensor in SENSORS:
                for field, width in (('xyz', 3), ('feats', N_ATTRIBUTES), ('rn', 1), ('origin', 1)):
                    key = f'sensor_{sensor}_{field}'
                    if key not in data:
                        raise ValueError(f'{self.files[idx]}: missing {key}; regenerate with preprocessing/preprocess_paper_fixed.py sensors')
                    value = data[key]
                    if value.shape != (self.npoints, width):
                        raise ValueError(f'{self.files[idx]}: {key} must have shape ({self.npoints}, {width}), got {value.shape}')
                    sample[key] = torch.from_numpy(value.astype(np.float32))
        sample['label'] = torch.tensor(self.label[idx], dtype=torch.long)
        segment_id = self.segment_ids[idx]
        return segment_id, segment_id, sample
