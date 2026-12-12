# Preprocessing (Optech Titan)

`preprocess_paper_fixed.py` produces both input formats from the raw LAS files in
`full_data_Optech_Titan/` and the benchmark split in `training-and-test-segments-with-species.csv`
(the same 6,326 trees and the same split code as the HeliALS project).

Optech Titan (paper Table 2): channels 1550 / 1064 / 532 nm (`user_data` 1/2/3),
range-corrected intensity only, about 11-13 pts/m2 per channel.

1. **prepare** (once, no randomness) -> `data/cache/Titan_prepared_v1/`:
   remove ground (2), building (6) and noise (7) so only vegetation (5) remains,
   5 cm voxelization per channel (practically no effect at this density),
   intensity of each channel from its nearest point within 1.0 m (2 x the largest
   beam footprint, 50 cm; about 95-97 % coverage for 1550/1064 nm and 74 % for 532 nm),
   within-tree median fill for the rest. The provider's RGB fields (pre-transferred
   intensities) are not used. The cache counts as complete only after `complete.json`
   is written; an interrupted run resumes where it stopped.
2. **seed** (fixed baseline, per seed) -> `data/Titan_paper2048_seedN/*.npy` (2048, 7):
   xyz (unit sphere), intensity 1550/1064/532 (scaled to [0, 1]), return number.
3. **sensors** (learnable fusion, per seed) -> `data/Titan_paper_sensors2048_seedN/*.npz`,
   one pool per channel (683/683/682 points) with its own intensity, real-point masks
   and `fusion_stats.json`.

Both seed stages use the same seed-dependent split (5% of the original training
set as validation, stratified by species; test set unchanged), the same
1st/99th-percentile scaling fitted on that seed's training trees, and
farthest-point sampling with a start point and padding drawn from (seed, tree).
Titan trees are sparse (median about 1,080 vegetation points), so most trees are
padded to 2048 points with repeated points (as for the paper's Titan models).

`main.py` runs the needed seed stage automatically. Manual use:

```bash
python preprocessing/preprocess_paper_fixed.py prepare
python preprocessing/preprocess_paper_fixed.py seed --seeds 2 4 8 16 32
python preprocessing/preprocess_paper_fixed.py sensors --seeds 2 4 8 16 32
```

Attribute transfer checks up to eight nearest spatial candidates within 1.0 m.

Data, cache, split and normalization paths in generated JSON metadata are relative
to the project root (the directory containing `main.py`), not the shell's working
directory. Keep the project directory layout when moving it. Project-local symlink
paths are preserved; external data paths use `..` and need the same relative layout.
Moving a project does not require refitting its normalization statistics. Existing
run/checkpoint provenance is not rewritten when metadata is migrated; old exports
must still pass their normal compatibility checks.
