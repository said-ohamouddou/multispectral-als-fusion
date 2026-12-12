# Learnable fusion

`BackboneWithFusion` (`with_fusion.py`) turns the three per-scanner pools into a
(B, 8192, 16) cloud (unit-sphere XYZ, 12 learned features, return number) and
passes it to any registered backbone. `model.fusion.type` (or `--fusion`) selects:

| Type | Module | Trainable parameters |
| --- | --- | ---: |
| `fastkan` | `fastkan_fusion.py`: FastKAN encoder per scanner, pooled whole-tree context, gated residual | 3,511 |
| `mlp` | `mlp_attention_fusion.py`: every FastKAN block replaced by an MLP block | 3,526 |
| `attention` | `mlp_attention_fusion.py`: points attend to the three masked scanner summaries | 3,515 |

All three standardize attributes with the seed's training-only `fusion_stats.json`,
ignore padded/absent-scanner points (origin = 0) when pooling, and use no
spatial neighbour search. During training the runner augments attributes per
scanner before fusion and coordinates after fusion (`post_fusion_augment`),
matching the fixed baseline's augmentation.

`origin` masks spectral encodings and scanner-summary pooling only. Padded or
borrowed XYZ/return-number rows still reach normalization and the backbone.
The mask is not a guarantee that those rows have no geometric influence.
Fixed-versus-learned results compare complete input pipelines: scanner sampling,
interpolation, and standardization also differ. The per-scanner no-fusion ablation
is a useful control; it does not make the merged-cloud fixed baseline input-identical.
