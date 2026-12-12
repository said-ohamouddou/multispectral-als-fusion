# Preprocessing

`preprocess_paper_fixed.py` produces both input formats from the raw LAS files in
`full_data_HeliALS/` and the benchmark split in `training-and-test-segments-with-species.csv`.

1. **prepare** (once, no randomness) -> `data/cache/HeliALS_prepared_v3/`:
   ground/noise removal, 5 cm voxelization per scanner, missing values
   (Deviation/intensity = 65535; the value 1 is a real measurement), nearest
   valid attribute from each other scanner within 0.20 m, within-tree median fill.
2. **seed** (fixed baseline, per seed) -> `data/HeliALS_paper8192_seedN/*.npy` (8192, 16).
3. **sensors** (learnable fusion, per seed) -> `data/HeliALS_paper_sensors8192_seedN/*.npz`,
   one pool per scanner (2731/2731/2730 points), real-point masks and `fusion_stats.json`.

Both seed stages use the same seed-dependent split (5% of the original training
set as validation, stratified by species; test set unchanged), the same
1st/99th-percentile scaling fitted on that seed's training trees, and
farthest-point sampling with a start point and padding drawn from (seed, tree).

`main.py` runs the needed seed stage automatically. Manual use:

```bash
python preprocessing/preprocess_paper_fixed.py prepare
python preprocessing/preprocess_paper_fixed.py seed --seeds 2 4 8 16 32
python preprocessing/preprocess_paper_fixed.py sensors --seeds 2 4 8 16 32
```

Attribute transfer checks up to eight nearest spatial candidates within 0.20 m.
If those candidates lack an attribute, within-tree median imputation is used even
when a more distant valid point exists inside the radius. This is a bounded-search
implementation choice, not an exact interpolation specification from the paper.

Data, cache, split and normalization paths in generated JSON metadata are relative
to the project root (the directory containing `main.py`), not the shell's working
directory. Keep the project directory layout when moving it. Project-local symlink
paths are preserved; external data paths use `..` and need the same relative layout.
Moving a project does not require refitting its normalization statistics. Existing
run/checkpoint provenance is not rewritten when metadata is migrated; old exports
must still pass their normal compatibility checks.
