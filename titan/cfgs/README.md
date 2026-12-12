# Configurations

Optech Titan version of the HeliALS framework: same experiments, seeds, splits and training
setup (Taher et al., 2026, ISPRS J. Photogramm. Remote Sens. 233, Table 3 Titan models) for four backbones:

| Folder | Model |
| --- | --- |
| `fixed-fusion-paper/` | Fixed baseline: 7 precomputed inputs per point (xyz, 3 channel intensities, return number) |
| `learnable-fusion-paper/` | Learnable fusion (`--fusion fastkan`, `mlp` or `attention`, 283 / 283 / 282 parameters) |

| Backbone (`<name>.yml`) | Points | Data (`cfgs/dataset/`) |
| --- | --- | --- |
| Main experiment: `pointtransformer`, `pointnet`, `pointnet2` (MSG), `pointtransformerv2` | 2048 | `titan_fixed_paper2048.yml`, `titan_sensors_paper2048.yml` (683/683/682) |

Validation split: the same for every backbone and method of a seed — 5% of the 1,065
benchmark training trees (1,012 / 53), re-drawn per seed and stratified by species; the
5,261-tree test set is unchanged (`data/splits/titan_trainval5_seed*.json`).

`<name>.yml` uses plain cross-entropy; `<name>_weighted.yml` uses inverse-frequency
class weights. All configs share optimizer, schedule (AdamW 5e-4, cosine,
200 epochs), batch 16, seeds and the same assumed augmentation magnitudes;
`tests/test_mlp_attention_fusion.py` checks this.
The paper uses only the plain configs; the `_weighted` variants are supported and tested but were not trained.

Dataset paths contain `{seed}`: `--seed N` selects the split
`data/splits/titan_trainval5_seedN.json` and the seed's data folder, which
`main.py` builds automatically when missing (see `preprocessing/README.md`).
The benchmark test set (5,261 trees) is the same for every seed.

```bash
PY=python   # the environment with torch and the CUDA extensions, see ../requirements.txt
PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain          # main experiment: 4 backbones x 4 methods x 5 seeds
BACKBONES="pointnet" PYTHON_BIN=$PY bash scripts/train_all_paper.sh plain       # one backbone
$PY scripts/vote_pointtransformer.py --backbone pointnet --variant plain                 # 5-model voting
```

Runs are saved in `experiments/fixed-fusion-paper/<config>/paper_seedN/` and
`experiments/learnable-fusion-paper/<config>/<fusion>/paper_seedN/`; exports in
`results/paper_<variant>/<backbone>/`.
Output files are described in [metrics documentation](../tools/METRICS_JSON.md).

## Final-run protocol

These configs define a common 95/5 protocol, not an exact reproduction of every
Table 3 method. The reference uses 90/10 for PointNet and different PointNet++
inputs/splits. Freeze design choices using validation only; the five seeds vary
validation membership, preprocessing sampling, and initialization together.

After preparing the input data, run `python scripts/preflight_paper.py`. It checks all five
seed datasets and the complete config matrix. Keep the final run on one visible
GPU and use `--finetune_test`; legacy routes and approximate resume are rejected.
Completed runs without matching implementation fingerprints cannot be reused as
current results. The model and data changes require fresh runs.

The main fixed-versus-learned table is a comparison of input/fusion pipelines.
An isolated fusion-operator claim requires an identical-input control. Historical
freeze/grid experiments must not be used to select settings by test performance.

Start a checked final run with `bash scripts/final_paper_run.sh plain` (or `weighted`).
The launcher prepares the input data and completes preflight before starting training.
