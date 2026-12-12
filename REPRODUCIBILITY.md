# Reproducibility checks

These checks were run on the released repository, starting from a fresh copy and the raw LAS files of the
MS-ALS-SPECIES Zenodo record, as a reader would.

| | |
|---|---|
| Machine used for these checks | NVIDIA GeForce RTX 4060 Ti (16 GB), driver 560.35.05 |
| Software | Python 3.11, torch 2.4.1+cu118 (CUDA 11.8), numpy 1.26.0 and scipy 1.14.1 as in `requirements.txt` |
| Machine used for the paper's runs | NVIDIA RTX A4500 (20 GB), same package versions |

## Summary

| Check | HeliALS | Optech Titan |
|---|---|---|
| Unit tests with GPU (`python -m pytest -q`) | 57 passed | 61 passed |
| Input data rebuilt from the raw LAS files, compared with the paper's data (`scripts/verify_data.py`) | identical: cache + per-channel input, 5 seeds | identical: cache + per-channel and fixed input, 5 seeds |
| Released checkpoints on the rebuilt data (`scripts/evaluate_checkpoints.py`) | 88.7 % vote OA, identical to the paper | 83.0 % vote OA, identical to the paper |
| Predictions of the released checkpoints, tree by tree | 5,261 / 5,261 test trees identical, every seed and the vote | 5,261 / 5,261 identical |
| Training repeated on the same GPU | — | bit-identical weights (`--deterministic`) |
| Point Transformer + FastKAN retrained from scratch on a different GPU (5 seeds) | not run | 82.7 % hard-vote OA (paper 83.0 %) |

## 1. Input data

`preprocessing/preprocess_paper_fixed.py` (stages `prepare`, `sensors`, `seed`) was run on the raw LAS files.
Every point file of the cache and of each seed folder is byte-identical to the data used for the paper, and the
normalization statistics (`fusion_stats.json`) are identical. Only the creation time in `metadata.json` differs.
After building the data, run from `heliALS/` or `titan/`:

```bash
python scripts/verify_data.py
```

It prints `identical` or `DIFFERENT` for each data folder present under `data/`, comparing it with the digests of
the paper's data in `scripts/expected_data_sha256.json`.

**Package versions matter here.** With numpy 2.4 and scipy 1.17 instead of the pinned versions, 33 of the
6,326 Titan trees differ in 1 to 13 values each (ties in voxelization or in the neighbour search are broken
differently; coordinates move by at most 3 cm), and so `verify_data.py` reports every folder as different.
On those data, the released checkpoints still gave the same predictions for all 5,261 test trees.
Install from `requirements.txt` to rebuild the data exactly.

## 2. Released checkpoints

On the data rebuilt from the raw files, `scripts/evaluate_checkpoints.py` reproduces every single-model result
and the 5-model vote of the paper to 0.0 percentage points (table in the README). Comparison with the paper's
saved predictions: the same class for each of the 5,261 test trees, for each seed and for the vote, on both
datasets. This is the exact check of the reported results.

## 3. Retraining

Training is deterministic on a given GPU: two runs of the same command (`--deterministic`, same seed) gave
byte-identical checkpoints. It is not bit-identical across GPU models (CUDA floating-point results depend on the
hardware), so retrained runs differ from the paper's runs from the first epoch onwards and must be compared
statistically.

Optech Titan, Point Transformer + FastKAN, all five seeds retrained with the released code on the RTX 4060 Ti
(`main.py --config cfgs/learnable-fusion-paper/pointtransformer.yml --fusion fastkan --finetune_test --seed N
--exp_name paper_seedN --deterministic`, then `scripts/vote_pointtransformer.py --methods fastkan`):

| Seed | Retrained: selected epoch | test OA (%) | Paper: selected epoch | test OA (%) |
|---|---|---|---|---|
| 2 | 48 | 76.3 | 195 | 79.5 |
| 4 | 97 | 76.2 | 191 | 80.0 |
| 8 | 148 | 79.4 | 163 | 79.2 |
| 16 | 147 | 78.8 | 103 | 77.6 |
| 32 | 46 | 80.5 | 30 | 79.4 |
| Single model, mean ± SD | | 78.2 ± 2.0 | | 79.2 ± 0.9 |
| 5-model hard vote | | **82.7** (macro acc. 59.8, macro F1 59.8) | | **83.0** (60.5, 61.1) |

The checkpoint of each run is chosen on validation accuracy over 53 trees, so one validation tree is worth
1.9 points and decides which epoch is kept; this explains most of the single-model spread. The ensemble,
the configuration reported in the paper, is reproduced within 0.3 percentage points.
