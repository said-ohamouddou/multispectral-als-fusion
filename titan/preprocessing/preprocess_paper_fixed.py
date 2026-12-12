"""Fixed-fusion (static 7D) preprocessing of the Optech Titan data, following the
HeliALS pipeline of this framework and the Titan models of Taher et al. (2504.14337v2).

Optech Titan (Table 2 of the paper): channels 1550 / 1064 / 532 nm, range-corrected
intensity only (no reflectance, amplitude or deviation), about 11-13 pts/m2 per channel.
The paper's FGI-PointTransformer-DL-3D for Titan uses (3+4)D input with 2048 points:
coordinates, the intensity of the 3 channels (nearest-neighbour transfer) and the
return number.

Two stages, so every training seed gets its own split, statistics and sampling:

  prepare  (seed-independent, run once; no randomness)
    1. remove ground (class 2), building (class 6) and noise (class 7); only
       vegetation (class 5) remains
    2. 5 cm voxelization of each channel separately, then merge (kept from the
       HeliALS pipeline; it has practically no effect on these sparse data)
    3. no missing-value codes: the own-channel intensity is always a measurement
       (the provider's RGB fields with pre-transferred intensities are not used)
    4. every point receives the intensity of each channel from the nearest point of
       that channel within 1.0 m (2 x the largest Titan beam footprint, 50 cm)
    5. remaining gaps filled with the tree's own median of that channel
    -> <cache>/<segment>.npz

  seed  (per training seed)
    1. split: original benchmark test set unchanged; 5% of the original training
       set held out for validation, stratified by species and chosen by the seed
       (identical trees to the HeliALS project: same CSV, same split code)
    2. robust scaling statistics from this seed's training trees only:
       1st/99th percentiles and median of each attribute
    3. farthest-point sampling to N points; the start point and any padding of
       small trees are drawn from (seed, segment)
    4. XYZ to the unit sphere; attributes (v - p1) / (p99 - p1) clipped to
       [0, 1], missing channels set to the training median; return number raw
    -> data/Titan_paper<N>_seed<seed>/<segment>.npy  (N, 7)

  sensors  (per training seed, learnable fusion)
    same split, statistics and missing-value handling as "seed", but one pool
    per channel (2048 -> 683/683/682 points) with its own intensity,
    real-measurement masks and training-only fusion standardization statistics
    -> data/Titan_paper_sensors<N>_seed<seed>/<segment>.npz + fusion_stats.json

Usage:
  python preprocessing/preprocess_paper_fixed.py prepare
  python preprocessing/preprocess_paper_fixed.py seed --seeds 2 4 8 16 32
  python preprocessing/preprocess_paper_fixed.py sensors --seeds 2 4 8 16 32
(main.py runs "seed"/"sensors" automatically for the current --seed.)
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.experiment_provenance import file_sha256
from utils.local_fusion_data import manifest_hash
from utils.helials_split import read_source, save_manifest, project_path, project_relative_path  # noqa: E402
from utils.helials_benchmark_split import make_manifest  # noqa: E402

VERSION = 'titan_paper_v1'
SCANNERS = (1, 2, 3)  # user_data: 1 = 1550 nm, 2 = 1064 nm, 3 = 532 nm
ATTRIBUTES = ('intensity',)
MISSING_CODES = {}  # Titan own-channel intensities have no missing-value code
REMOVED_CLASSES = (2, 6, 7)  # ground, building, noise -> vegetation (5) remains
DEFAULT_INPUT = ROOT / 'preprocessing/full_data_Optech_Titan'
DEFAULT_RADIUS = 1.0
DEFAULT_CACHE = ROOT / 'data/cache/Titan_prepared_v1'
DEFAULT_CSV = ROOT / 'preprocessing/training-and-test-segments-with-species.csv'
STAT_POINTS_PER_TREE = 4096


# --------------------------------------------------------------------------- shared helpers

# attribute-major order, as in the HeliALS project
ATTR_NAMES = ['intensity_1550', 'intensity_1064', 'intensity_532', 'return_number']

DIM_NAMES = ['x', 'y', 'z'] + ATTR_NAMES

def remove_noise_and_ground(xyz, all_attrs, classification,
                            use_sor=False, sor_neighbors=20, sor_std_ratio=2.0):
    """
    Remove ground (class 2), building (class 6) and noise (class 7): the Titan
    segments are classified 2/5/6/7, so only vegetation (5) remains, the
    equivalent of removing 2 and 7 from the HeliALS data (unclassified tree points).
    SOR is optional and OFF by default (the paper mentions none).
    """
    # Step 1: Remove by classification
    if classification is not None:
        valid_mask = ~np.isin(classification, REMOVED_CLASSES)
        xyz = xyz[valid_mask]
        all_attrs = {k: v[valid_mask] for k, v in all_attrs.items()}

    if not use_sor or len(xyz) < sor_neighbors + 1:
        return xyz, all_attrs

    # Optional SOR using scipy cKDTree
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=sor_neighbors + 1)
    mean_dists = dists[:, 1:].mean(axis=1)

    global_mean = mean_dists.mean()
    global_std = mean_dists.std()
    threshold = global_mean + sor_std_ratio * global_std

    inlier_mask = mean_dists <= threshold
    xyz = xyz[inlier_mask]
    all_attrs = {k: v[inlier_mask] for k, v in all_attrs.items()}

    return xyz, all_attrs

def voxel_downsample_vectorized(xyz, all_attrs, voxel_size=0.05):
    """
    Vectorized voxel downsampling.
    For each voxel, keeps the point closest to voxel center.
    """
    N = len(xyz)
    if N == 0:
        return xyz, all_attrs

    xyz_min = xyz.min(axis=0)
    voxel_idx = np.floor((xyz - xyz_min) / voxel_size).astype(np.int64)

    dims = voxel_idx.max(axis=0) + 1
    keys = (voxel_idx[:, 0] * (dims[1] * dims[2])
            + voxel_idx[:, 1] * dims[2]
            + voxel_idx[:, 2])

    sort_order = np.argsort(keys)
    keys_sorted = keys[sort_order]

    unique_keys, start_idx, counts = np.unique(
        keys_sorted, return_index=True, return_counts=True
    )

    selected = np.empty(len(unique_keys), dtype=np.int64)

    for v in range(len(unique_keys)):
        s = start_idx[v]
        c = counts[v]
        group = sort_order[s:s + c]

        if c == 1:
            selected[v] = group[0]
        else:
            center = xyz_min + (voxel_idx[group[0]] + 0.5) * voxel_size
            dists = np.sum((xyz[group] - center) ** 2, axis=1)
            selected[v] = group[np.argmin(dists)]

    xyz = xyz[selected]
    all_attrs = {k: v[selected] for k, v in all_attrs.items()}
    return xyz, all_attrs

def normalize_to_unit_sphere(xyz):
    """Normalize XYZ to unit sphere (centroid subtraction + max-distance scaling)."""
    centroid = xyz.mean(axis=0)
    centered = xyz - centroid
    max_dist = np.max(np.linalg.norm(centered, axis=1))
    if max_dist > 0:
        normalized = centered / max_dist
    else:
        normalized = centered
    return normalized, centroid, max_dist


# --------------------------------------------------------------------------- prepare

def mark_missing(attrs):
    for name, code in MISSING_CODES.items():
        values = attrs[name]
        attrs[name] = np.where(values == code, np.nan, values)
    return attrs


def voxelize_per_scanner(xyz, attrs, voxel_size):
    keep_xyz, keep_attrs = [], {k: [] for k in attrs}
    for sid in SCANNERS:
        mask = attrs['user_data'] == sid
        if not mask.any():
            continue
        v_xyz, v_attrs = voxel_downsample_vectorized(xyz[mask], {k: v[mask] for k, v in attrs.items()}, voxel_size)
        keep_xyz.append(v_xyz)
        for k in attrs:
            keep_attrs[k].append(v_attrs[k])
    if not keep_xyz:
        return xyz[:0], {k: v[:0] for k, v in attrs.items()}
    return np.concatenate(keep_xyz), {k: np.concatenate(v) for k, v in keep_attrs.items()}


def transfer_attributes(xyz, attrs, radius, neighbours):
    """(N, 3, A) scanner-major attributes: own value, else first valid among the nearest `neighbours` within radius."""
    n = len(xyz)
    out = np.full((n, 3, len(ATTRIBUTES)), np.nan, dtype=np.float64)
    for c, sid in enumerate(SCANNERS):
        own = attrs['user_data'] == sid
        if not own.any():
            continue
        source = np.stack([attrs[a][own] for a in ATTRIBUTES], axis=1)
        out[own, c] = source
        others = np.flatnonzero(~own)
        if not len(others):
            continue
        k = min(neighbours, int(own.sum()))
        dist, idx = cKDTree(xyz[own]).query(xyz[others], k=k, distance_upper_bound=radius)
        dist, idx = dist.reshape(len(others), k), idx.reshape(len(others), k)
        in_range = np.isfinite(dist)
        idx = np.where(in_range, idx, 0)
        for a in range(len(ATTRIBUTES)):
            values = source[idx, a]
            valid = in_range & np.isfinite(values)
            has = valid.any(axis=1)
            first = valid.argmax(axis=1)
            out[others[has], c, a] = values[has, first[has]]
    return out


def to_feature_order(per_scanner):
    """(N, 3 scanners, A attributes) -> (N, 3A) in ATTR_NAMES order (attribute-major)."""
    return per_scanner.transpose(0, 2, 1).reshape(len(per_scanner), -1)


def prepare_one(task):
    las_path, output, voxel_size, radius, neighbours = task
    import laspy
    target = output / (las_path.stem + '.npz')
    if target.exists():
        return las_path.stem, 'cached', None
    try:
        las = laspy.read(las_path)
        xyz = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)
        attrs = {'user_data': np.asarray(las.user_data, dtype=np.int64),
                 'return_number': np.asarray(las.return_number, dtype=np.float64),
                 **{a: np.asarray(getattr(las, a), dtype=np.float64) for a in ATTRIBUTES}}
        n_original = len(xyz)
        xyz, attrs = remove_noise_and_ground(xyz, attrs, np.asarray(las.classification, dtype=np.int32))
        n_clean = len(xyz)
        xyz, attrs = voxelize_per_scanner(xyz, attrs, voxel_size)
        if not len(xyz):
            return las_path.stem, 'empty', None
        n_missing_codes = int(sum(np.sum(attrs[k] == v) for k, v in MISSING_CODES.items()))
        attrs = mark_missing(attrs)
        feats = to_feature_order(transfer_attributes(xyz, attrs, radius, neighbours))
        n_after_transfer = int(np.isnan(feats).sum())
        medians = np.full(feats.shape[1], np.nan)
        present = ~np.all(np.isnan(feats), axis=0)
        medians[present] = np.nanmedian(feats[:, present], axis=0)
        feats = np.where(np.isnan(feats) & present, medians, feats)
        offset = xyz.min(axis=0)
        tmp = target.with_name(target.stem + '.tmp.npz')
        np.savez(tmp, xyz=(xyz - offset).astype(np.float32), offset=offset,
                 feats=feats.astype(np.float32), return_number=attrs['return_number'].astype(np.float32),
                 scanner=attrs['user_data'].astype(np.int8))
        tmp.replace(target)
        return las_path.stem, 'ok', dict(original=n_original, after_cleaning=n_clean, after_voxel=len(xyz),
                                         missing_codes=n_missing_codes, missing_after_transfer=n_after_transfer,
                                         absent_channels=int((~present).sum()))
    except Exception as exc:  # reported, never silently dropped
        return las_path.stem, 'error', repr(exc)


def run_prepare(args):
    output = project_path(args.cache)
    input_folder = project_path(args.input)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(input_folder.glob('*.las'))
    if not files:
        sys.exit(f'No .las files in {input_folder}')
    settings = dict(version=VERSION, voxel_size_m=args.voxel_size, voxelization='per scanner',
                    nn_radius_m=args.radius, nn_candidates=args.neighbours,
                    missing_codes=MISSING_CODES, classes_removed=list(REMOVED_CLASSES),
                    within_tree_fill='median of the tree for that channel', input=project_relative_path(input_folder))
    settings_path = output / 'settings.json'
    if settings_path.exists():
        previous_settings = json.loads(settings_path.read_text())
        if 'input' in previous_settings:
            previous_settings['input'] = project_relative_path(previous_settings['input'])
        if previous_settings != settings:
            sys.exit(f'{output} was prepared with different settings; choose another --cache folder')
    settings_path.write_text(json.dumps(settings, indent=2))
    (output / 'complete.json').unlink(missing_ok=True)
    tasks = [(f, output, args.voxel_size, args.radius, args.neighbours) for f in files]
    stats, errors, start = {}, {}, time.time()
    with mp.Pool(args.workers) as pool:
        for i, (stem, status, info) in enumerate(pool.imap_unordered(prepare_one, tasks, chunksize=4), 1):
            if status == 'ok':
                stats[stem] = info
            elif status in ('error', 'empty'):
                errors[stem] = info or status
            if i % 200 == 0 or i == len(tasks):
                rate = i / (time.time() - start)
                print(f'prepared {i}/{len(tasks)}  ({rate:.1f} trees/s, errors {len(errors)})', flush=True)
    log = output / 'prepare_log.json'
    previous = json.loads(log.read_text()) if log.exists() else {'trees': {}, 'errors': {}}
    previous['trees'].update(stats)
    previous['errors'] = errors
    log.write_text(json.dumps(previous, indent=1))
    if errors:
        sys.exit(f'{len(errors)} trees failed; see {log}')
    (output / 'complete.json').write_text(json.dumps(dict(trees=len(previous['trees']), settings=settings), indent=2))
    print(f'Cache ready: {output}')


def cache_ready(cache):
    """An interrupted prepare leaves settings.json but no complete.json; it then resumes."""
    return (project_path(cache) / 'complete.json').exists()


# --------------------------------------------------------------------------- seed

def tree_rng(seed, stem):
    digest = hashlib.sha256(f'{seed}:{stem}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def sample_indices(xyz, n_points, rng, fps):
    """FPS with a random start (via permutation); small trees padded with random repeats."""
    n = len(xyz)
    if n <= n_points:
        idx = np.concatenate([np.arange(n), rng.choice(n, n_points - n, replace=True)])
        return rng.permutation(idx)
    perm = rng.permutation(n)
    return perm[fps(xyz[perm], n_points)]


def gpu_fps():
    import torch
    import pointnet2_ops._ext as ext

    def fps(xyz, n_points):
        tensor = torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32))[None].cuda()
        return ext.furthest_point_sampling(tensor, n_points)[0].long().cpu().numpy()
    return fps


def cpu_fps(xyz, n_points):
    idx = np.zeros(n_points, dtype=np.int64)
    dist = np.full(len(xyz), np.inf)
    for i in range(1, n_points):
        dist = np.minimum(dist, ((xyz - xyz[idx[i - 1]]) ** 2).sum(1))
        idx[i] = dist.argmax()
    return idx


def fit_statistics(cache, train_ids, seed, low, high):
    rng = np.random.default_rng(seed)
    samples = []
    for stem in tqdm(train_ids, desc=f'seed {seed}: statistics', unit='tree', dynamic_ncols=True):
        feats = np.load(cache / f'{stem}.npz')['feats']
        take = rng.choice(len(feats), min(STAT_POINTS_PER_TREE, len(feats)), replace=False)
        samples.append(feats[take])
    values = np.concatenate(samples)
    stats = {}
    for i, name in enumerate(ATTR_NAMES[:-1]):
        column = values[:, i][np.isfinite(values[:, i])]
        lo, hi = np.percentile(column, [low, high])
        stats[name] = dict(p_low=float(lo), p_high=float(hi), median=float(np.median(column)))
    return stats


def build_sample(data, stats, n_points, rng, fps):
    xyz, feats, rn = data['xyz'].astype(np.float64), data['feats'].astype(np.float64), data['return_number']
    idx = sample_indices(xyz, n_points, rng, fps)
    xyz_n, _, _ = normalize_to_unit_sphere(xyz[idx])
    feats = feats[idx]
    scaled = np.empty_like(feats)
    for i, name in enumerate(ATTR_NAMES[:-1]):
        s = stats[name]
        column = np.where(np.isnan(feats[:, i]), s['median'], feats[:, i])
        span = s['p_high'] - s['p_low']
        scaled[:, i] = np.clip((column - s['p_low']) / span, 0, 1) if span > 0 else 0.0
    return np.hstack([xyz_n, scaled, rn[idx, None]]).astype(np.float32)


def select_fps(cpu=False):
    if cpu:
        return cpu_fps
    try:
        return gpu_fps()
    except (ImportError, RuntimeError, AssertionError):
        print('pointnet2_ops/CUDA unavailable: using CPU FPS (slow)')
        return cpu_fps


def is_built(output, seed, points, low=1.0, high=99.0, val_fraction=0.05):
    """True when output holds complete data for exactly this seed, split and these settings."""
    path = project_path(output) / 'metadata.json'
    if not path.exists():
        return False
    meta = json.loads(path.read_text())
    return (meta.get('version') == VERSION and meta.get('seed') == seed and meta.get('points') == points
            and meta.get('attribute_scaling', {}).get('percentiles') == [low, high]
            and meta.get('val_fraction', 0.05) == val_fraction)  # folders built before this field: 5%


def read_prepare_settings(cache):
    settings = json.loads((project_path(cache) / 'settings.json').read_text())
    if 'input' in settings:
        settings['input'] = project_relative_path(settings['input'])
    return settings


def build_seed(seed, points, output, split_path, cache=DEFAULT_CACHE, csv=DEFAULT_CSV,
               val_fraction=0.05, low=1.0, high=99.0, fps=None):
    """Split, training-only statistics and seed-dependent sampling for one seed."""
    cache, output, split_path = map(project_path, (cache, output, split_path))
    csv = project_path(csv)
    if not cache_ready(cache):
        raise FileNotFoundError(f'{cache} is not (completely) prepared; run the prepare stage first')
    records = read_source(csv)
    missing = [s for s in records if not (cache / f'{s}.npz').exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} segments missing from the cache, e.g. {missing[:3]}')
    fps = fps or select_fps()
    manifest = make_manifest(records, val_fraction, seed)
    save_manifest(manifest, split_path)
    (output / 'metadata.json').unlink(missing_ok=True)  # incomplete until rewritten below
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stats = fit_statistics(cache, manifest['splits']['train'], seed, low, high)
    hashes = {}
    stems = sorted(records)
    for stem in tqdm(stems, desc=f'seed {seed}: {points}-point sampling', unit='tree', dynamic_ncols=True):
        with np.load(cache / f'{stem}.npz') as data:
            sample = build_sample(data, stats, points, tree_rng(seed, stem), fps)
        np.save(output / f'{stem}.npy', sample)
        hashes[f'{stem}.npy'] = file_sha256(output / f'{stem}.npy')
    metadata = dict(version=VERSION, seed=seed, created=datetime.now(timezone.utc).isoformat(),
                    manifest_sha256=manifest_hash(manifest), file_sha256=hashes,
                    points=points, val_fraction=val_fraction, dimensions=DIM_NAMES,
                    prepared_cache=project_relative_path(cache), prepare_settings=read_prepare_settings(cache),
                    split=project_relative_path(split_path), split_counts=manifest['counts'],
                    sampling='farthest-point sampling, start point and padding drawn from (seed, segment)',
                    xyz='unit sphere',
                    attribute_scaling=dict(method='percentile min-max, clipped to [0, 1]',
                                           percentiles=[low, high],
                                           fitted_on=f"{manifest['counts']['train']} training trees of this seed",
                                           points_per_tree=STAT_POINTS_PER_TREE, missing_scanner='training median',
                                           statistics=stats),
                    return_number='raw')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'seed {seed}: wrote {output} and {split_path.name} {manifest["counts"]} '
          f'in {time.time() - start:.0f}s', flush=True)


def _ensure(output, cache, ready, build, log):
    """Serialize concurrent runs of one seed; prepare the cache if needed; build unless ready."""
    import fcntl
    output = project_path(output)
    cache = project_path(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output.parent / f'.{output.name}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache_ready(cache):
            log(f'Preparing the seed-independent cache {cache} (reads all LAS files once)')
            run_prepare(argparse.Namespace(cache=Path(cache), input=DEFAULT_INPUT,
                                           voxel_size=0.05, radius=DEFAULT_RADIUS, neighbours=8,
                                           workers=max(1, mp.cpu_count() - 4)))
        if ready():
            log(f'Seed data ready: {output}')
            return
        build()


def ensure_seed_data(seed, points, output, split_path, val_fraction=0.05, cache=DEFAULT_CACHE,
                     csv=DEFAULT_CSV, low=1.0, high=99.0, log=print):
    """Called by main.py for fixed fusion: build this seed's 7D data unless already built."""
    def build():
        log(f'Preprocessing seed {seed}: split, training-only statistics, {points}-point sampling -> {output}')
        build_seed(seed, points, output, split_path, cache, csv, val_fraction, low, high)
    _ensure(output, cache, lambda: is_built(output, seed, points, low, high, val_fraction) and project_path(split_path).exists(),
            build, log)


# --------------------------------------------------------------------------- per-scanner pools (learnable fusion)

SENSOR_NAMES = ('1550', '1064', '532')


def split_points(total, n_sensors=3):
    """2048 -> [683, 683, 682]: per-scanner pool sizes summing to the fixed-fusion point count."""
    base, extra = divmod(total, n_sensors)
    return [base + (i < extra) for i in range(n_sensors)]


def build_sensor_sample(data, stats, sizes, rng, fps):
    """One pool per scanner: its own points and own scaled attributes.

    origin = 1 marks one copy of each real measurement; repeats used to pad a
    small pool, and pools of scanners absent from the tree, have origin = 0.
    An absent scanner's pool borrows other scanners' geometry with training-median
    attributes, and is masked out by the fusion module.
    """
    xyz, feats, rn, scanner = data['xyz'], data['feats'].astype(np.float64), data['return_number'], data['scanner']
    out = {}
    for c, (name, size) in enumerate(zip(SENSOR_NAMES, sizes)):
        columns = [a * 3 + c for a in range(len(ATTRIBUTES))]  # attribute-major cache order
        names = [ATTR_NAMES[i] for i in columns]
        own = np.flatnonzero(scanner == SCANNERS[c])
        if len(own) >= size:
            idx = own[sample_indices(xyz[own].astype(np.float64), size, rng, fps)]
            origin = np.ones(size, dtype=np.float32)
            values = feats[idx][:, columns]
        elif len(own):
            pad = rng.choice(len(own), size - len(own), replace=True)
            order = rng.permutation(size)
            local = np.concatenate([np.arange(len(own)), pad])[order]
            idx = own[local]
            origin = (order < len(own)).astype(np.float32)  # first copies are the real ones
            values = feats[idx][:, columns]
        else:
            idx = rng.choice(len(xyz), size, replace=len(xyz) < size)
            origin = np.zeros(size, dtype=np.float32)
            values = np.array([[stats[n]['median'] for n in names]] * size)
        scaled = np.empty_like(values)
        for j, n in enumerate(names):
            st = stats[n]
            column = np.where(np.isnan(values[:, j]), st['median'], values[:, j])
            span = st['p_high'] - st['p_low']
            scaled[:, j] = np.clip((column - st['p_low']) / span, 0, 1) if span > 0 else 0.0
        out[f'sensor_{name}_xyz'] = xyz[idx].astype(np.float32)
        out[f'sensor_{name}_feats'] = scaled.astype(np.float32)
        out[f'sensor_{name}_rn'] = rn[idx, None].astype(np.float32)
        out[f'sensor_{name}_origin'] = origin[:, None]
    return out


def is_sensor_built(output, seed, points, low=1.0, high=99.0, val_fraction=0.05):
    path = project_path(output) / 'metadata.json'
    if not path.exists() or not (project_path(output) / 'fusion_stats.json').exists():
        return False
    meta = json.loads(path.read_text())
    return (meta.get('version') == VERSION + '_sensors' and meta.get('seed') == seed
            and meta.get('points_per_sensor') == split_points(points)
            and meta.get('attribute_scaling', {}).get('percentiles') == [low, high]
            and meta.get('val_fraction', 0.05) == val_fraction)  # folders built before this field: 5%


def build_sensor_seed(seed, points, output, split_path, cache=DEFAULT_CACHE, csv=DEFAULT_CSV,
                      val_fraction=0.05, low=1.0, high=99.0, fps=None):
    """Per-scanner pools with the fixed-fusion split, scaling and sampling policy for one seed."""
    from utils.local_fusion_data import manifest_hash
    cache, output, split_path = map(project_path, (cache, output, split_path))
    csv = project_path(csv)
    if not cache_ready(cache):
        raise FileNotFoundError(f'{cache} is not (completely) prepared; run the prepare stage first')
    records = read_source(csv)
    missing = [s for s in records if not (cache / f'{s}.npz').exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} segments missing from the cache, e.g. {missing[:3]}')
    fps = fps or select_fps()
    sizes = split_points(points)
    manifest = make_manifest(records, val_fraction, seed)
    save_manifest(manifest, split_path)
    for name in ('metadata.json', 'fusion_stats.json'):
        (output / name).unlink(missing_ok=True)  # incomplete until rewritten below
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stats = fit_statistics(cache, manifest['splits']['train'], seed, low, high)  # identical to fixed fusion
    train = set(manifest['splits']['train'])
    hashes = {}
    sums = {n: [np.zeros(len(ATTRIBUTES)), np.zeros(len(ATTRIBUTES)), 0] for n in SENSOR_NAMES}
    for stem in tqdm(sorted(records), desc=f'seed {seed}: per-scanner sampling', unit='tree', dynamic_ncols=True):
        with np.load(cache / f'{stem}.npz') as data:
            sample = build_sensor_sample(data, stats, sizes, tree_rng(seed, stem), fps)
        np.savez(output / f'{stem}.npz', **sample)
        hashes[f'{stem}.npz'] = file_sha256(output / f'{stem}.npz')
        if stem in train:  # fusion standardization: real training measurements only
            for n in SENSOR_NAMES:
                real = sample[f'sensor_{n}_feats'][sample[f'sensor_{n}_origin'][:, 0] > 0.5].astype(np.float64)
                sums[n][0] += real.sum(0)
                sums[n][1] += (real ** 2).sum(0)
                sums[n][2] += len(real)
    sensors = {}
    for n, (total, squares, count) in sums.items():
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
        sensors[n] = dict(mean=mean.tolist(), std=np.maximum(std, 1e-6).tolist(), count=int(count))
    (output / 'fusion_stats.json').write_text(json.dumps(dict(
        version=1, fit_subset='train', manifest_sha256=manifest_hash(manifest),
        data_path=project_relative_path(output), feature_order=list(ATTRIBUTES),
        note='mean/std of the [0, 1]-scaled attributes of real (origin = 1) points of this seed\'s training trees',
        sensors=sensors), indent=2))
    metadata = dict(version=VERSION + '_sensors', seed=seed, created=datetime.now(timezone.utc).isoformat(),
                    manifest_sha256=manifest_hash(manifest), file_sha256=hashes,
                    points=points, points_per_sensor=sizes, val_fraction=val_fraction, sensors=list(SENSOR_NAMES),
                    prepared_cache=project_relative_path(cache), prepare_settings=read_prepare_settings(cache),
                    split=project_relative_path(split_path), split_counts=manifest['counts'],
                    sampling='farthest-point sampling per scanner, start point and padding drawn from (seed, segment)',
                    origin='1 = one copy of each real measurement; 0 = padding repeat or absent scanner',
                    xyz='tree-local metres (the fusion module normalizes to the unit sphere)',
                    attribute_scaling=dict(method='percentile min-max, clipped to [0, 1] (same as fixed fusion)',
                                           percentiles=[low, high], statistics=stats),
                    fusion_statistics='fusion_stats.json', return_number='raw')
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'seed {seed}: wrote {output} {manifest["counts"]} in {time.time() - start:.0f}s', flush=True)


def ensure_seed_sensor_data(seed, points, output, split_path, val_fraction=0.05, cache=DEFAULT_CACHE,
                            csv=DEFAULT_CSV, low=1.0, high=99.0, log=print):
    """Called by main.py for learnable fusion: build this seed's per-scanner pools unless already built."""
    def build():
        log(f'Preprocessing seed {seed}: split, training-only statistics, '
            f'{split_points(points)} per-scanner sampling -> {output}')
        build_sensor_seed(seed, points, output, split_path, cache, csv, val_fraction, low, high)
    _ensure(output, cache, lambda: is_sensor_built(output, seed, points, low, high, val_fraction)
            and project_path(split_path).exists(), build, log)


def data_folder(points, seed, val_fraction, sensors=False):
    """Same names as the dataset configs: 5% split -> ..._seed<N>, 10% -> ..._val10_seed<N>."""
    base = f'Titan_paper_sensors{points}' if sensors else f'Titan_paper{points}'
    suffix = '' if abs(val_fraction - 0.05) < 1e-9 else f'_val{round(100 * val_fraction)}'
    return ROOT / f'data/{base}{suffix}_seed{seed}'


def split_file(seed, val_fraction):
    return ROOT / f'data/splits/titan_trainval{round(100 * val_fraction)}_seed{seed}.json'


def run_seed(args):
    fps = select_fps(args.cpu)
    for seed in args.seeds:
        output = data_folder(args.points, seed, args.val_fraction)
        if is_built(output, seed, args.points, args.low, args.high, args.val_fraction) and not args.overwrite:
            print(f'seed {seed}: {output} already built, skipping (use --overwrite to rebuild)')
            continue
        try:
            build_seed(seed, args.points, output, split_file(seed, args.val_fraction),
                       args.cache, args.csv, args.val_fraction, args.low, args.high, fps)
        except FileNotFoundError as exc:
            sys.exit(str(exc))


def run_sensors(args):
    for seed in args.seeds:
        output = data_folder(args.points, seed, args.val_fraction, sensors=True)
        if is_sensor_built(output, seed, args.points, args.low, args.high, args.val_fraction) and not args.overwrite:
            print(f'seed {seed}: {output} already built, skipping (use --overwrite to rebuild)')
            continue
        build_sensor_seed(seed, args.points, output, split_file(seed, args.val_fraction),
                          args.cache, args.csv, args.val_fraction, args.low, args.high)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='stage', required=True)
    prep = sub.add_parser('prepare', help='seed-independent cleaning, voxelization and attribute transfer')
    prep.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    prep.add_argument('--voxel-size', type=float, default=0.05)
    prep.add_argument('--radius', type=float, default=DEFAULT_RADIUS)
    prep.add_argument('--neighbours', type=int, default=8, help='candidates searched for a valid attribute value')
    prep.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 4))
    seed = sub.add_parser('seed', help='seed-dependent split, statistics and sampling')
    seed.add_argument('--seeds', type=int, nargs='+', required=True)
    seed.add_argument('--points', type=int, default=2048)
    seed.add_argument('--csv', type=Path, default=DEFAULT_CSV)
    seed.add_argument('--val-fraction', type=float, default=0.05)
    seed.add_argument('--low', type=float, default=1.0, help='lower scaling percentile')
    seed.add_argument('--high', type=float, default=99.0, help='upper scaling percentile')
    seed.add_argument('--cpu', action='store_true', help='CPU farthest-point sampling (slow)')
    seed.add_argument('--overwrite', action='store_true')
    sensors = sub.add_parser('sensors', help='seed-dependent per-scanner pools for learnable fusion')
    for option in ('--seeds', '--points', '--csv', '--val-fraction', '--low', '--high'):
        action = next(a for a in seed._actions if option in a.option_strings)
        sensors._add_action(action)
    sensors.add_argument('--overwrite', action='store_true')
    for parser in (prep, seed, sensors):
        parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    args = p.parse_args()
    {'prepare': run_prepare, 'seed': run_seed, 'sensors': run_sensors}[args.stage](args)


if __name__ == '__main__':
    main()
