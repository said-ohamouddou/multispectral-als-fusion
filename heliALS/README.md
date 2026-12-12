# HeliALS — fixed vs learnable fusion

Experiments of the manuscript on the HeliALS data of the HeliALS–Optech Titan tree species benchmark
(Taher et al., 2026, ISPRS J. Photogramm. Remote Sens. 233). The Optech Titan project (`../titan`) is a copy of
this project adapted to the Titan data; its README lists the differences.

- **Data:** three Riegl channels (1550 / 905 / 532 nm) with intensity, amplitude, reflectance and echo deviation
  per return; ground and noise classes 2 and 7 removed; missing attributes coded 65535.
- **Inputs:** fixed (merged cloud of 8,192 points, 16 values per point, attributes of the other channels
  transferred from neighbors within 0.20 m) and per-channel (pools of 2,731 + 2,731 + 2,730 points).
- **Methods:** fixed, FastKAN, MLP and attention fusion (3,511 / 3,526 / 3,515 parameters).
- **Backbones:** Point Transformer, PointNet, PointNet++ (MSG), Point Transformer V2.
- **Seeds and split:** seeds 2, 4, 8, 16, 32; per seed, 1,012 training and 53 validation trees drawn from the
  1,065 benchmark training trees; the 5,261-tree benchmark test set is the same for every seed
  (`data/splits/helials_trainval5_seed*.json`).
- **Ablations (Point Transformer):** frozen fusion (`scripts/ablation_fusion_type.sh`), no context
  (`scripts/ablation_nocontext.sh`), and per-channel input without fusion, equal return counts and source flag
  (`scripts/run_ablation_controls.sh`).

## Install

`requirements.txt` lists the exact package versions (Python 3.11, torch 2.4.1 with CUDA 11.8) and the two CUDA
extensions that are built from source.

## Run

From this folder, set `PY` to the Python executable of that environment:

```bash
PY=python
PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain                                # all backbones x methods x seeds
BACKBONES="pointtransformer" PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain   # one backbone
$PY scripts/vote_pointtransformer.py --backbone pointtransformer --variant plain     # 5-model vote
$PY -m pytest -q                                                                     # tests
```

Preprocessing runs automatically per seed (`preprocessing/README.md`). Configurations and output folders are
described in `cfgs/README.md`. To evaluate the released checkpoints, see the top-level README
(`scripts/evaluate_checkpoints.py`).

## Code changes after training (provenance)

Each run records the sha256 of every source file it used (`run_metadata.json`, `source_sha256`). Code changed
after training is listed in `PROVENANCE_CHANGES.json` (file, old and new hash, date, reason, affected runs).
The vote and check scripts accept a run only if every difference between its recorded hashes and the current
code is listed there (`utils/experiment_provenance.py`). The reason given in `PROVENANCE_CHANGES.json` is the
record of what changed. New runs record the hashes of the code as released, so this check only concerns the
paper's original runs.
