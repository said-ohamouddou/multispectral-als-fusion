"""Benchmark loaders: seed-dependent validation from original training, untouched original test IDs."""
from .build import DATASETS
from .TreeSpeciesDatasetHELIALS import TreeSpeciesDatasetHELIALS
from .HeliALSPerSensorDataset import HeliALSPerSensorDataset
from utils.helials_benchmark_split import dataset_partition


@DATASETS.register_module()
class HeliALSBenchmarkFixedDataset(TreeSpeciesDatasetHELIALS):
    partition_loader = staticmethod(dataset_partition)

    def __init__(self, config):
        super().__init__(config)
        if config.get('PREPROCESSING') == 'paper_fixed':
            check_data_provenance(config, self.manifest, points=self.num_points)
        # Ablation control (opt-in): append the one-hot source channel of each point after the
        # return number (columns 7-9), built by preprocessing/build_source_flags.py.
        self.source_flags = None
        if config.get('SOURCE_FLAG_PATH'):
            import json
            from utils.helials_split import project_path
            folder = project_path(config.SOURCE_FLAG_PATH)
            meta = json.loads((folder / 'metadata.json').read_text())
            fixed_meta = json.loads((project_path(config.DATA_PATH) / 'metadata.json').read_text())
            if meta['fixed_file_sha256'] != fixed_meta['file_sha256']:
                raise ValueError(f'{folder}: source flags were built for a different fixed-input build')
            self.source_flags = folder
            self.input_dim += 3

    def __getitem__(self, item):
        name, segment, (points, label) = super().__getitem__(item)
        if self.source_flags is not None:
            import numpy as np
            flags = np.load(self.source_flags / f'{segment}.npy', allow_pickle=False)[:self.num_points]
            points = np.hstack([points, flags]).astype(np.float32)
        return name, segment, (points, label)


def check_data_provenance(config, manifest, points=None, points_per_sensor=None):
    """Seed-dependent data must have been built for this split: same seed, validation
    fraction and split file (its scaling statistics are fitted on that split's training trees)."""
    import json
    from pathlib import Path
    from utils.helials_split import project_path
    folder = project_path(config.DATA_PATH)
    meta_path = folder / 'metadata.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'{folder}: incomplete or missing seed data (no metadata.json)')
    meta = json.loads(meta_path.read_text())
    from utils.local_fusion_data import manifest_hash
    from utils.experiment_provenance import file_sha256
    problems = []
    if meta.get('manifest_sha256') != manifest_hash(manifest):
        problems.append('metadata is not bound to this split; verify/rebuild seed data')
    extension = '.npz' if points_per_sensor is not None else '.npy'
    hashes = meta.get('file_sha256', {})
    expected = {sid + extension for ids in manifest['splits'].values() for sid in ids}
    if set(hashes) != expected:
        problems.append('missing or inconsistent per-file content fingerprints')
    if not problems:
        for sid in manifest['splits'][config.subset]:
            name = sid + extension
            if file_sha256(folder / name) != hashes[name]:
                problems.append(f'{name}: content differs from verified dataset build')
                break
    if meta.get('seed') != manifest['seed']:
        problems.append(f"seed {meta.get('seed')} != split seed {manifest['seed']}")
    if abs(meta.get('val_fraction', 0.05) - manifest['val_fraction']) > 1e-9:  # folders built before this field: 5%
        problems.append(f"val_fraction {meta.get('val_fraction', 0.05)} != split {manifest['val_fraction']}")
    if Path(meta.get('split', '')).name != Path(config.SPLIT_PATH).name:
        problems.append(f"built from split {Path(meta.get('split', '')).name}, config uses {Path(config.SPLIT_PATH).name}")
    if points is not None and meta.get('points', 0) < points:
        problems.append(f"{meta.get('points')} points < N_POINTS {points}")
    if points_per_sensor is not None and meta.get('points_per_sensor') != points_per_sensor:
        problems.append(f"pools {meta.get('points_per_sensor')} != {points_per_sensor}")
    if problems:
        raise ValueError(f'{folder} does not match this configuration: ' + '; '.join(problems))


@DATASETS.register_module()
class HeliALSPaperSensorDataset(HeliALSPerSensorDataset):
    """Seed-dependent per-scanner pools from preprocessing/preprocess_paper_fixed.py (sensors stage).

    Same split and attribute scaling as the paper-aligned fixed data. Pools may
    differ in size (POINTS_PER_SENSOR, e.g. 683/683/682 = 2048) and origin
    masks are exact (1 = one copy of each real measurement), so no repair is needed.
    """
    partition_loader = staticmethod(dataset_partition)

    def __init__(self, config):
        from utils.local_fusion_data import read_statistics, manifest_hash
        from utils.helials_split import project_path
        super().__init__(config)
        self.points_per_sensor = [int(n) for n in config.POINTS_PER_SENSOR]
        if len(self.points_per_sensor) != 3 or min(self.points_per_sensor) < 1:
            raise ValueError('POINTS_PER_SENSOR must list three positive pool sizes')
        folder = project_path(config.DATA_PATH)
        check_data_provenance(config, self.manifest, points_per_sensor=self.points_per_sensor)
        stats = read_statistics(project_path(config.NORMALIZATION_PATH))
        if stats['manifest_sha256'] != manifest_hash(self.manifest):
            raise ValueError('Normalization was fitted on a different split')
        if project_path(stats['data_path']).resolve() != folder.resolve():
            raise ValueError('Normalization was fitted on a different input folder')
        self.equalize_counts = bool(config.get('EQUALIZE_CHANNEL_COUNTS', False))
        self.equalize_seed = config.get('seed')

    def __getitem__(self, idx):
        import numpy as np
        import torch
        from utils.local_fusion_data import SENSORS, N_ATTRIBUTES
        sample = {}
        with np.load(self.files[idx], allow_pickle=False) as data:
            for sensor, n in zip(SENSORS, self.points_per_sensor):
                for field, width in (('xyz', 3), ('feats', N_ATTRIBUTES), ('rn', 1), ('origin', 1)):
                    key = f'sensor_{sensor}_{field}'
                    value = data[key]
                    if value.shape != (n, width):
                        raise ValueError(f'{self.files[idx]}: {key} must have shape ({n}, {width}), got {value.shape}')
                    sample[key] = torch.from_numpy(value.astype(np.float32))
        segment_id = self.segment_ids[idx]
        if self.equalize_counts:
            self._equalize_channel_counts(sample, segment_id)
        sample['label'] = torch.tensor(self.label[idx], dtype=torch.long)
        return segment_id, segment_id, sample

    def _equalize_channel_counts(self, sample, segment_id):
        """Ablation control (opt-in): every available channel keeps the same number of real returns.

        Pools are padded with repeats of real points, so the share of repeated rows reveals each
        channel's return count. Here each channel keeps n_min = min over available channels of its
        real returns (a fixed random subset per seed and tree), and its pool is refilled by cycling
        those rows (origin 1 for one copy, 0 for repeats). Multiplicities are then equal across
        channels, so per-wavelength return counts are no longer visible; the cost is that channels
        with more returns lose some of them.
        """
        import hashlib
        import numpy as np
        import torch
        from utils.local_fusion_data import SENSORS
        real = {s: torch.nonzero(sample[f'sensor_{s}_origin'][:, 0] > 0.5)[:, 0] for s in SENSORS}
        counts = [len(v) for v in real.values() if len(v)]
        if not counts:
            return
        n_min = min(counts)
        digest = hashlib.sha256(f'{self.equalize_seed}:{segment_id}:equalize'.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
        for s in SENSORS:
            rows = real[s]
            if not len(rows):
                continue  # absent channel: keep the borrowed rows as they are
            n = sample[f'sensor_{s}_origin'].shape[0]
            keep = rows[torch.from_numpy(np.sort(rng.choice(len(rows), n_min, replace=False)))]
            order = keep[torch.arange(n) % n_min]
            order = order[torch.from_numpy(rng.permutation(n))]
            first = torch.zeros(n, dtype=torch.bool)
            seen = set()
            for i, r in enumerate(order.tolist()):
                if r not in seen:
                    seen.add(r)
                    first[i] = True
            for field in ('xyz', 'feats', 'rn'):
                sample[f'sensor_{s}_{field}'] = sample[f'sensor_{s}_{field}'][order]
            sample[f'sensor_{s}_origin'] = first[:, None].float()
