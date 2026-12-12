"""Original benchmark test set, with stratified validation from training only."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .helials_split import (SPECIES_NAMES, project_path, dataset_partition as partition)

DEFAULT_SPLIT_PATH = project_path('data/splits/helials_trainval5_seed42.json')
POLICY = 'original_test__train_pool_stratified_validation'


def make_manifest(records, val_fraction=0.05, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError('val_fraction must be between zero and one')
    test, groups = [], defaultdict(list)
    for stem, record in sorted(records.items()):
        if not stem or Path(stem).name != stem or '\\' in stem:
            raise ValueError(f'Invalid segment ID: {stem!r}')
        flag, species = record['original_test_set_flag'], record['species_code']
        if flag not in (0, 1) or species not in range(1, 10):
            raise ValueError(f'Invalid original flag or species for {stem}')
        if flag == 1:
            test.append(stem)
        else:
            groups[species].append(stem)
    size = sum(map(len, groups.values()))
    n_val = int(size * val_fraction + 0.5)
    if not test or not 0 < n_val < size:
        raise ValueError('Need nonempty training, validation and test sets')
    exact = {s: len(ids) * val_fraction for s, ids in groups.items()}
    quotas = {s: int(n) for s, n in exact.items()}
    order = sorted(groups, key=lambda s: (-(exact[s] - quotas[s]), s))
    for species in order[:n_val - sum(quotas.values())]:
        quotas[species] += 1
    train, val = [], []
    for species, ids in sorted(groups.items()):
        ranked = sorted(ids, key=lambda stem: (hashlib.sha256(f'{seed}:{stem}'.encode()).hexdigest(), stem))
        val.extend(ranked[:quotas[species]])
        train.extend(ranked[quotas[species]:])
    splits = {'train': sorted(train), 'val': sorted(val), 'test': sorted(test)}
    canonical = json.dumps(records, sort_keys=True, separators=(',', ':'))
    return dict(version=1, policy=POLICY, validation_source='original_train',
                val_fraction=val_fraction, seed=seed,
                source_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
                classes=SPECIES_NAMES, records=dict(sorted(records.items())), splits=splits,
                counts={k: len(v) for k, v in splits.items()},
                species_counts={k: dict(sorted(Counter(str(records[i]['species_code']) for i in v).items()))
                                for k, v in splits.items()})


def load_manifest(path=DEFAULT_SPLIT_PATH):
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}: missing; main.py builds it for the current --seed '
                                '(or run preprocessing/preprocess_paper_fixed.py seed --seeds N)')
    manifest = json.loads(path.read_text())
    if manifest.get('policy') != POLICY or manifest != make_manifest(
            manifest['records'], manifest['val_fraction'], manifest['seed']):
        raise ValueError(f'{path}: inconsistent or unsupported original-training validation split')
    return manifest


def dataset_partition(config, extension):
    if not hasattr(config, 'SPLIT_PATH'):
        raise ValueError('The benchmark loader requires SPLIT_PATH')
    return partition(config, extension, manifest_loader=load_manifest)
