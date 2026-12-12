"""One persisted HeliALS partition shared by static and learned-fusion models."""
import csv
import json
from pathlib import Path
import tempfile
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPECIES_NAMES = ['Pine', 'Spruce', 'Birch', 'Maple', 'Aspen', 'Rowan', 'Oak', 'Linden', 'Alder']


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative_path(path):
    """Serialize a path relative to this project, independent of the working directory.

    Keep project-local symlink names intact. External paths use ``..`` and require
    the same relative directory layout when the project is moved.
    """
    return Path(os.path.relpath(project_path(path), PROJECT_ROOT)).as_posix()


def read_source(csv_path, eligible_csv=None):
    """Read original 0=train/1=test flags; optionally restrict to a quality list."""
    with open(csv_path, newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'test_site_name', 'segment_id', 'species_code', 'test_set_flag'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{csv_path}: required columns are {sorted(required)}. '
                             'Original train/test membership cannot be inferred from species labels.')
        rows = list(reader)
    eligible = None
    if eligible_csv:
        with open(eligible_csv, newline='') as handle:
            eligible = {f"{r['test_site_name']}_{int(r['segment_id'])}" for r in csv.DictReader(handle)}
    records = {}
    for row in rows:
        stem = f"{row['test_site_name']}_{int(row['segment_id'])}"
        if stem in records:
            raise ValueError(f'Duplicate segment: {stem}')
        species, flag = int(row['species_code']), int(row['test_set_flag'])
        if species not in range(1, 10) or flag not in (0, 1):
            raise ValueError(f'{stem}: expected species 1..9 and ORIGINAL test_set_flag 0 or 1')
        records[stem] = {'species_code': species, 'original_test_set_flag': flag}
    if eligible is not None:
        missing = eligible - records.keys()
        if missing:
            raise ValueError(f'{len(missing)} eligible segments missing from original split CSV: {sorted(missing)[:5]}')
        records = {k: v for k, v in records.items() if k in eligible}
    return records


def save_manifest(manifest, path, overwrite=False):
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing == manifest:
            return
        if not overwrite:
            raise ValueError(f'{path} contains a different split; use --overwrite explicitly to replace it')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(manifest, handle, indent=2)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dataset_partition(config, extension, manifest_loader):
    """Resolve exactly the same IDs and labels for .npy and .npz consumers."""
    subset = config.subset
    if subset not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown subset: {subset}')
    path = config.SPLIT_PATH
    manifest = manifest_loader(path)
    for key, expected in (('seed', manifest['seed']), ('val_ratio', manifest['val_fraction'])):
        if hasattr(config, key) and getattr(config, key) != expected:
            raise ValueError(f'{key} conflicts with shared manifest {path}')
    ids = manifest['splits'][subset]
    folder = project_path(config.DATA_PATH)
    files = [folder / (stem + extension) for stem in ids]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} required {subset} files missing in {folder}: {missing[:5]}. '
                                'Do not silently drop samples: fusion and baselines must use identical IDs.')
    labels = [manifest['records'][stem]['species_code'] - 1 for stem in ids]
    return manifest, ids, files, labels
