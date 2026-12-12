# Learned fusion of wavelength-specific returns for tree species classification from multispectral ALS

Code and checkpoint evaluation tools for the manuscript

> S. Ohamouddou, H. El Afia, A. El Afia, R. Chiheb, A. Ben Hamza.
> *Learned fusion of wavelength-specific returns for tree species classification from multispectral airborne
> laser scanning: when does it help?* Submitted to the ISPRS Journal of Photogrammetry and Remote Sensing.

Multispectral ALS returns from different wavelengths are usually merged into one point cloud: each point gets
the attributes of the other channels from nearby returns ("attribute transfer", called *fixed* input here).
We instead keep the returns of each channel separate, encode them per channel, and fuse them with a small
learned module (FastKAN, MLP or attention) that also receives whole-tree context from all channels.
The fused points feed a standard point cloud backbone (Point Transformer, PointNet, PointNet++,
Point Transformer V2). The paper reports gains on Titan for three backbones, losses for PointNet++,
and no robust learned-fusion gain on HeliALS. The controls support a channel-aware input representation;
they do not isolate channel identity from per-channel return counts.

Both datasets come from the HeliALS–Optech Titan benchmark: 1,065 training trees and the same 5,261 test trees,
9 species.

| Dataset | Channels | Released configuration | Single model OA (5 seeds) | 5-model vote OA |
|---|---|---|---|---|
| HeliALS | 1550 / 905 / 532 nm | Point Transformer + FastKAN | 85.8 ± 0.7 % | **88.7 %** |
| Optech Titan | 1550 / 1064 / 532 nm | Point Transformer + FastKAN | 79.2 ± 0.9 % | **83.0 %** |

The checkpoint archives for this configuration contain five seeds per dataset; see
[Released checkpoints](#released-checkpoints).

## The data

Each tree is recorded by three laser channels. HeliALS is about 40 times denser than Optech Titan, which is why
transferring attributes between channels is a mild approximation on HeliALS but needs a wide search radius on
Titan. Both figures show every return of the raw LAS files (no sampling); only the ground and noise classes are
removed, as in the preprocessing.

![The same nine trees, one per species, from HeliALS and Optech Titan](docs/figures/trees_by_species.png)

![One spruce split into its three wavelength-specific return sets, HeliALS and Optech Titan](docs/figures/tree_by_channel.png)

<sub>Side views, height above the lowest return. One tree per species: a single dominant or isolated tree whose
field-measured height is closest to the species median. Data: MS-ALS-SPECIES (Hyyppä et al., 2026),
CC BY-NC-ND 4.0.</sub>

## Repository layout

```
heliALS/            experiments on the HeliALS data
titan/              the same code adapted to the Optech Titan data (its README lists the differences)
checkpoints/        SHA256SUMS of the released checkpoints; unzip the release assets here
```

Each dataset folder is a self-contained project, run from inside that folder:

```
main.py                     training + test of one run (config, fusion type, seed)
backbonds/                  backbones and the fusion modules (fastkan_fusion.py, mlp_attention_fusion.py)
datasets/                   fixed-input and per-channel datasets
preprocessing/              LAS files -> per-seed training data (see preprocessing/README.md)
cfgs/                       configs of every experiment in the paper (see cfgs/README.md)
scripts/
  train_all_paper.sh        main experiment: backbones x methods x 5 seeds, then the 5-model vote
  ablation_*.sh             Point Transformer ablations (frozen fusion, no fusion, no context)
  run_ablation_controls.sh  additional controls (equal return counts, source flag, ...)
  sensitivity_num_grids.sh  number of FastKAN grids (HeliALS)
  prepare_data.sh          prepare both input formats for all five seeds
  run_everything.sh         main experiments and standard ablations, restartable
  vote_pointtransformer.py  5-seed soft and hard voting of trained runs
  evaluate_checkpoints.py   evaluation of the released checkpoints
  verify_data.py            check that the built input data are identical to the paper's
tools/, utils/              training loop, metrics, split and provenance helpers
tests/                      unit tests (pytest)
data/splits/                the train/validation split of each seed (5 % of the training trees for validation)
```

## Installation

Tested with Python 3.11, PyTorch 2.4.1 and CUDA 11.8 on Linux with one NVIDIA GPU.

```bash
git clone https://github.com/said-ohamouddou/multispectral-als-fusion.git
cd multispectral-als-fusion
conda create -n msals python=3.11 -y
conda activate msals
pip install -r heliALS/requirements.txt      # same packages as titan/requirements.txt
```

Two CUDA extensions are not on PyPI and must be built against the installed torch (CUDA 11.8 toolkit with
`nvcc` required). `requirements.txt` gives the sources:

```bash
pip install --no-build-isolation <path to pointnet2_ops_lib>   # PointNet++, farthest-point sampling
pip install --no-build-isolation <path to pointops>            # Point Transformer (V2)
```

Check the installation with the unit tests (no data needed):

```bash
(cd heliALS && python -m pytest -q)
(cd titan && python -m pytest -q)
```

## Data

The data are the MS-ALS-SPECIES dataset of Hyyppä et al. (2026), openly available on Zenodo:
<https://doi.org/10.5281/zenodo.17077255> (CC BY-NC-ND 4.0). They are not included in this repository.
Download and unzip the point clouds into the `preprocessing/` folder of each project:

```
heliALS/preprocessing/full_data_HeliALS/*.las          from full_data_HeliALS.zip       (11.4 GB)
titan/preprocessing/full_data_Optech_Titan/*.las       from full_data_Optech_Titan.zip  (201 MB)
```

The species labels and the benchmark train/test split, `training-and-test-segments-with-species.csv`, are
already in both `preprocessing/` folders (an unmodified copy of the file in the Zenodo record).

Preprocessing runs automatically the first time a seed is needed. `run_everything.sh` and
`final_paper_run.sh` first build both input formats for all five seeds and then validate the data. It can also be run by hand, e.g.:

```bash
cd heliALS
python preprocessing/preprocess_paper_fixed.py prepare                       # once: cleaning, voxelization, attribute transfer
python preprocessing/preprocess_paper_fixed.py sensors --seeds 2 4 8 16 32   # per-channel input (learned fusion)
python preprocessing/preprocess_paper_fixed.py seed --seeds 2 4 8 16 32      # fixed input
```

The seed fixes the validation split, the normalization statistics (fitted on that seed's training trees) and
the point sampling. The test trees are the same for every seed.

Check that the data you built are byte-identical to the data used for the paper:

```bash
python scripts/verify_data.py      # "identical" for every data folder present under data/
```

This holds with the package versions of `requirements.txt`; other numpy/scipy versions break a few ties
differently (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

## Training

From inside `heliALS/` or `titan/`, with `PYTHON_BIN` the Python of the environment:

```bash
# one run: Point Transformer + FastKAN fusion, seed 2
python main.py --config cfgs/learnable-fusion-paper/pointtransformer.yml --fusion fastkan \
    --finetune_test --seed 2 --exp_name paper_seed2 --deterministic

# main experiment for one backbone (fixed, FastKAN, MLP, attention x 5 seeds), then the 5-model vote
BACKBONES="pointtransformer" PYTHON_BIN=python bash scripts/train_all_paper.sh plain

# main experiments, frozen/no-fusion/no-context ablations, and HeliALS sensitivity sweep
PYTHON_BIN=python bash scripts/run_everything.sh
# controls, run separately: nofusion | eqcount | srcflag | nocontext (| padcopy on Titan)
bash scripts/run_ablation_controls.sh eqcount
```

Runs are written to `experiments/learnable-fusion-paper/<config>/<fusion>/paper_seed<N>/` and
`experiments/fixed-fusion-paper/<config>/paper_seed<N>/` (checkpoint `ckpt-best.pth`, chosen on validation
accuracy; `final_metrics.json`; `test_predictions.json`). Votes are written to
`results/paper_plain/<backbone>/voting/`. Configurations, output files and the training protocol are described
in `cfgs/README.md` and `tools/METRICS_JSON.md`.

## Released checkpoints

Point Transformer + FastKAN fusion, seeds 2, 4, 8, 16 and 32, for each dataset (weights only, 13.3 MB each).
Download the two archives from the
[releases page](https://github.com/said-ohamouddou/multispectral-als-fusion/releases) into `checkpoints/`:

| Asset | Contents |
|---|---|
| `checkpoints_heliALS_pointtransformer_fastkan.zip` | `heliALS/pointtransformer_fastkan_seed{2,4,8,16,32}.pth` |
| `checkpoints_titan_pointtransformer_fastkan.zip` | `titan/pointtransformer_fastkan_seed{2,4,8,16,32}.pth` |

```bash
cd checkpoints
unzip checkpoints_heliALS_pointtransformer_fastkan.zip
unzip checkpoints_titan_pointtransformer_fastkan.zip
sha256sum -c SHA256SUMS
```

Each file holds the model weights (`base_model`), the full training config of the run (`config`), the `seed`,
the selected `epoch`, the `class_names` and the run's test metrics (`test`). The seed's test data must be built
(automatically, from the LAS files above), because the normalization and the point sampling depend on the seed.

Evaluate one dataset's five models and their majority vote (ties broken by the mean softmax probability):

```bash
cd heliALS
python scripts/evaluate_checkpoints.py --checkpoints ../checkpoints/heliALS --output results/release
cd ../titan
python scripts/evaluate_checkpoints.py --checkpoints ../checkpoints/titan --output results/release
```

Expected output:

| | HeliALS OA | macro acc. | macro F1 | Titan OA | macro acc. | macro F1 |
|---|---|---|---|---|---|---|
| seed 2 | 86.2 | 68.5 | 68.6 | 79.5 | 55.2 | 56.1 |
| seed 4 | 85.5 | 66.6 | 65.2 | 80.0 | 57.7 | 58.3 |
| seed 8 | 85.8 | 70.0 | 70.5 | 79.2 | 56.3 | 57.0 |
| seed 16 | 84.9 | 65.5 | 66.5 | 77.6 | 56.3 | 57.0 |
| seed 32 | 86.6 | 69.4 | 69.9 | 79.4 | 58.0 | 55.5 |
| **vote** | **88.7** | **72.1** | **73.4** | **83.0** | **60.5** | **61.1** |

The script prints the expected value next to each result. `--output` saves the per-tree predictions
(`predictions.csv`) and the metrics (`metrics.json`).

## Reproducibility

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) reports the checks we ran from a fresh copy of this repository and the
raw Zenodo files: the rebuilt input data are byte-identical to the paper's, the released checkpoints reproduce
every reported value and the prediction of every test tree, training is deterministic on a given GPU, and
retraining all five Titan seeds on a different GPU gives 82.7 % vote OA (paper: 83.0 %).

## Citation

If you use this code or the checkpoints, please cite the paper (citation will be updated on publication):

```bibtex
@article{ohamouddou2026learnedfusion,
  title   = {Learned fusion of wavelength-specific returns for tree species classification from multispectral
             airborne laser scanning: when does it help?},
  author  = {Ohamouddou, Said and El Afia, Hanaa and El Afia, Abdellatif and Chiheb, Raddouane and
             Ben Hamza, A.},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  note    = {Submitted},
  year    = {2026}
}
```

and the dataset and benchmark:

- M. Hyyppä et al. (2026). Multispectral airborne laser scanning dataset for tree species classification:
  MS-ALS-SPECIES. *ISPRS Open Journal of Photogrammetry and Remote Sensing* 21, 100142.
- J. Taher et al. (2026). Multispectral airborne laser scanning for tree species classification: A benchmark of
  machine learning and deep learning algorithms. *ISPRS Journal of Photogrammetry and Remote Sensing* 233,
  278–309.

## Development

Run each dataset's test suite from its own folder; both use the same package names.
Tests use synthetic data. The Titan neighborhood tests require CUDA; the remaining tests run on CPU
with the installed extensions. For static checks, install Ruff separately and run `ruff check .`.

The `backbonds/` directory name and HeliALS dataset class names are retained for compatibility with saved
configurations and weights. The two dataset projects remain independent so that their channel layouts,
preprocessing constants and model widths cannot be mixed accidentally. Runtime output, raw point clouds,
checkpoints, caches and local environment files are excluded from Git.

## License

Project-authored code is released under the MIT License (`LICENSE`). Third-party portions retain their own
terms, including Apache 2.0 for the adapted FastKAN layers and registry utility, MIT notices for the training framework and
backbones, and the Unlicense for PointNet++. See [THIRD_PARTY.md](THIRD_PARTY.md) and the retained notices.
The data are not covered by this license; they are distributed by their authors under CC BY-NC-ND 4.0.
