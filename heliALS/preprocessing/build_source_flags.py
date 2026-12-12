"""Source-channel flags for the fixed HeliALS input (ablation control: merged cloud + source flag).

For every tree and seed, the farthest-point sampling of the "seed" stage is repeated with the
same per-tree random generator, the sample is rebuilt with the seed's stored statistics, and it
must reproduce the stored fixed-input file exactly. Only then the one-hot source channel of each
sampled point (1550, 905, 532 nm, from the prepared cache) is written as a (N, 3) float32 array:
  data/HeliALS_paper8192_srcflag_seed{seed}/{stem}.npy  + metadata.json
The fixed-input folders are read only. The loader appends the flags after the return number when
the dataset config sets SOURCE_FLAG_PATH (columns 16-18; not touched by attribute augmentation).

  python preprocessing/build_source_flags.py --seeds 2 4 8 16 32
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import preprocess_paper_fixed as prep  # noqa: E402
from utils.experiment_provenance import file_sha256  # noqa: E402
from utils.helials_split import project_path  # noqa: E402


def build(seed, points=8192):
    fixed = project_path(f'data/HeliALS_paper{points}_seed{seed}')
    out = project_path(f'data/HeliALS_paper{points}_srcflag_seed{seed}')
    meta = json.loads((fixed / 'metadata.json').read_text())
    stats = meta['attribute_scaling']['statistics']
    cache = project_path(meta['prepared_cache'])
    fps = prep.select_fps()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metadata.json').unlink(missing_ok=True)
    hashes, mismatched = {}, []
    for name in tqdm(sorted(meta['file_sha256']), desc=f'seed {seed}', unit='tree'):
        stem = name[:-4]
        with np.load(cache / f'{stem}.npz') as data:
            xyz = data['xyz'].astype(np.float64)
            idx = prep.sample_indices(xyz, points, prep.tree_rng(seed, stem), fps)
            rebuilt = prep.build_sample(data, stats, points, prep.tree_rng(seed, stem), fps)
            scanner = data['scanner'][idx]
        stored = np.load(fixed / name)
        if not np.array_equal(rebuilt, stored):
            mismatched.append(stem)
            continue
        flags = np.stack([scanner == s for s in prep.SCANNERS], axis=1).astype(np.float32)
        np.save(out / name, flags)
        hashes[name] = file_sha256(out / name)
    if mismatched:
        raise SystemExit(f'seed {seed}: {len(mismatched)} trees did not reproduce the fixed input, '
                         f'e.g. {mismatched[:3]}; no metadata written')
    (out / 'metadata.json').write_text(json.dumps(dict(
        seed=seed, points=points, created=datetime.now(timezone.utc).isoformat(),
        columns=['from_1550nm', 'from_905nm', 'from_532nm'],
        fixed_input=str(fixed.name), fixed_manifest_sha256=meta['manifest_sha256'],
        fixed_file_sha256=meta['file_sha256'], file_sha256=hashes,
        check='every fixed-input file reproduced exactly from the cache before writing its flags'), indent=1))
    print(f'seed {seed}: {len(hashes)} flag files written to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seeds', type=int, nargs='+', default=[2, 4, 8, 16, 32])
    for s in p.parse_args().seeds:
        build(s)
