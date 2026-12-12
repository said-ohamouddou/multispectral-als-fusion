# Third-party components

The top-level MIT license applies to project-authored code. Retained component notices take precedence
for their respective implementations.

| Component | Location in each dataset project | Retained terms |
|---|---|---|
| Dataset registry | `utils/registry.py` | Apache 2.0, Open-MMLab; [license copy](third_party/Apache-2.0.txt) |
| Training framework | `LICENSE` | MIT, copyright 2022 Renrui Zhang |
| PointNet | `backbonds/pointnet/LICENSE` | MIT, copyright 2019 benny |
| PointNet++ | `backbonds/pointnet2/LICENSE` | Unlicense |
| Point Transformer | `backbonds/pointtransformer/LICENSE` | MIT, copyright 2023 Pointcept |
| Point Transformer V2 | `backbonds/pointtransformerv2/LICENSE` | MIT, copyright 2023 Pointcept |
| FastKAN layers and RBF helpers | `backbonds/torch_fast_kan.py`, `backbonds/fast_kan_utils.py` | Apache 2.0, copyright 2024 Li, Ziyao; [license copy](third_party/Apache-2.0.txt) |

The FastKAN layers are adapted from [ZiyaoLi/fast-kan](https://github.com/ZiyaoLi/fast-kan).
Local modifications split the helpers, retain fixed Gaussian grids as buffers, validate basis settings,
and support sensor-specific normalization. Model architecture references are given in the module docstrings.

CUDA extensions are installed separately from the sources listed in `requirements.txt`; their upstream
licenses apply. The MS-ALS-SPECIES data are distributed separately by the dataset authors under their
own license and are not covered by the software license.

The dataset registry is adapted from [MMCV](https://github.com/open-mmlab/mmcv); its use of this
project's configuration builder and sequence-validation helper is documented in the module.
