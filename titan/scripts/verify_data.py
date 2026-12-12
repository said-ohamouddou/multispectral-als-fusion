"""Check that locally built input data are byte-identical to the data used for the paper.

Preprocessing (preprocessing/preprocess_paper_fixed.py) writes the seed-independent cache and the per-seed folders
under data/. This script hashes every data file of each folder present locally (.npz / .npy point files byte by byte,
fusion_stats.json by content; metadata.json is skipped because it holds a creation time) and compares one digest per folder
with scripts/expected_data_sha256.json, computed from the paper's data.

  python scripts/verify_data.py                 # every expected folder that exists under data/

Run from the dataset folder (the one containing main.py). With the package versions of requirements.txt the
digests match exactly. Other numpy/scipy versions can break ties differently in voxelization or neighbour search
and change a few values in a small fraction of the trees, which changes the digests of all folders built from
them (see REPRODUCIBILITY.md).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / 'scripts/expected_data_sha256.json'


def hashed_files(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file()
                  and (p.suffix in ('.npz', '.npy') or p.name == 'fusion_stats.json'))


def folder_digest(folder):
    """sha256 over the sorted 'relative path  sha256' lines of the folder's data files."""
    lines = []
    for path in hashed_files(folder):
        h = hashlib.sha256()
        if path.suffix == '.json':  # by content: formatting (e.g. a final newline) does not matter
            h.update(json.dumps(json.loads(path.read_text()), sort_keys=True).encode())
        else:
            with open(path, 'rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
        lines.append(f'{path.relative_to(folder).as_posix()}  {h.hexdigest()}\n')
    return dict(files=len(lines), sha256=hashlib.sha256(''.join(lines).encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=ROOT / 'data', help='data folder (default: data/)')
    p.add_argument('--write', action='store_true', help=argparse.SUPPRESS)  # maintainers: record the reference
    args = p.parse_args()

    if args.write:
        folders = sorted(d for d in [*args.data.glob('*_seed*'), *args.data.glob('cache/*')] if d.is_dir())
        result = {d.relative_to(args.data).as_posix(): folder_digest(d) for d in folders}
        EXPECTED.write_text(json.dumps(result, indent=2) + '\n')
        print(f'wrote {len(result)} folder digests to {EXPECTED}')
        return

    expected = json.loads(EXPECTED.read_text())
    checked = mismatched = 0
    for name, ref in expected.items():
        folder = args.data / name
        if not folder.is_dir():
            continue
        got = folder_digest(folder)
        checked += 1
        if got == ref:
            print(f'identical  {name} ({got["files"]} files)')
        else:
            mismatched += 1
            print(f'DIFFERENT  {name}: {got["files"]} files (expected {ref["files"]})')
    if not checked:
        sys.exit(f'none of the expected folders exists under {args.data}; build the data first')
    print(f'{checked - mismatched} of {checked} folders identical to the paper\'s data')
    sys.exit(1 if mismatched else 0)


if __name__ == '__main__':
    main()
