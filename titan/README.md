# Optech Titan — fixed vs learnable fusion

Copy of the HeliALS project (`../heliALS`) adapted to the Optech Titan
data of the same benchmark (Taher et al., 2026, ISPRS J. Photogramm. Remote Sens. 233). Same experiments, seeds
(2, 4, 8, 16, 32), split protocol (95/5 of the 1,065 training trees, 5,261-tree test set;
the same trees as HeliALS), backbones (PointTransformer, PointNet, PointNet++, PointTransformerV2),
methods (fixed, FastKAN, MLP, attention), training setup, voting and metrics, plus the Point Transformer
ablations: frozen fusion (`scripts/ablation_fusion_type.sh`) and the ablation controls in
`scripts/run_ablation_controls.sh` (no fusion, no context, equal counts, source flag, padded rows copied).

## What differs from the HeliALS project

| | HeliALS project | This project (Optech Titan) |
|---|---|---|
| Raw data | `preprocessing/full_data_HeliALS` | `preprocessing/full_data_Optech_Titan` |
| Channels | 1550 / 905 / 532 nm | 1550 / **1064** / 532 nm |
| Classes removed | 2, 7 | 2, **6**, 7 (vegetation 5 remains) |
| Attributes per channel | intensity, amplitude, reflectance, deviation | intensity |
| Missing codes | 65535 | none |
| Cross-channel transfer radius | 0.20 m | 1.0 m |
| Points (fixed / per channel) | 8192 / 2731+2731+2730 | 2048 / 683+683+682 (paper's Titan models) |
| Fixed input | 16D | 7D: xyz, 3 intensities, return number |
| Fusion width | 4 -> 12 per scanner | 1 -> 3 per channel (encoders without LayerNorm) |
| Fusion parameters | FastKAN 3,511 / MLP 3,526 / attention 3,515 | 283 / 283 / 282 |
| Data folders | `data/HeliALS_*`, `helials_trainval5_seed*.json` | `data/Titan_*`, `titan_trainval5_seed*.json` |

Paper reference on Titan: FGI-PointTransformer-DL-3D 79.6 % OA / 56.0 % macro accuracy;
best method IBL-BalancedRF-ML 79.9 % / 57.6 %.

## Run

Install the packages in `requirements.txt` (Python 3.11, torch 2.4.1 with CUDA 11.8, and two CUDA extensions
built from source). Same commands as the HeliALS project (see `cfgs/README.md`), from this folder, with `PY` the
Python of that environment:

```bash
PY=python
PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain                           # all backbones x methods x seeds
BACKBONES="pointtransformer" PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain   # PointTransformer only
bash scripts/ablation_fusion_type.sh                                              # after PointTransformer
```

Preprocessing runs automatically per seed (`preprocessing/README.md`).
Tests: `$PY -m pytest -q` (runs `tests/`).

## Names inherited from the HeliALS project

Some modules and registered classes keep their HeliALS names although they also serve the Titan data:
`datasets/HeliALSBenchmarkDataset.py` (`HeliALSBenchmarkFixedDataset`, `HeliALSPaperSensorDataset`),
`datasets/HeliALSPerSensorDataset.py`, `datasets/TreeSpeciesDatasetHELIALS.py`, `utils/helials_split.py`
and `utils/helials_benchmark_split.py`. They are not renamed because the saved configurations of every
run refer to these names and the run provenance fingerprints these files (`PROVENANCE_CHANGES.json`).
`preprocessing/preprocess_paper_fixed.py` builds both the fixed and the per-channel inputs (`preprocessing/README.md`).

## Code changes after training (provenance)

Each run records the sha256 of every source file it used (`run_metadata.json`, `source_sha256`). Code changed
after training is listed in `PROVENANCE_CHANGES.json` (file, old and new hash, date, reason, affected runs).
The vote and check scripts accept a run only if every difference between its recorded hashes and the current
code is listed there (`utils/experiment_provenance.py`). For `backbonds/fastkan_fusion.py`, the
old and current fusion module were checked to give bit-identical outputs on the trained checkpoints. The reason
given in `PROVENANCE_CHANGES.json` is the record of what changed. New runs record the hashes of the code as
released, so this check only concerns the paper's original runs.
