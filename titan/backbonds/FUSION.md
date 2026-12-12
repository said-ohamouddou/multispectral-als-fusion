# Learnable fusion

`BackboneWithFusion` (`with_fusion.py`) turns the three per-scanner pools into a
(B, 2048, 7) cloud for Optech Titan (unit-sphere XYZ, 3 learned features, return number) and
passes it to any registered backbone. `model.fusion.type` (or `--fusion`) selects:

| Type | Module | Trainable parameters |
| --- | --- | ---: |
| `fastkan` | `fastkan_fusion.py`: FastKAN encoder per scanner, pooled whole-tree context, gated residual | 283 |
| `mlp` | `mlp_attention_fusion.py`: every FastKAN block replaced by an MLP block | 283 |
| `attention` | `mlp_attention_fusion.py`: points attend to the three masked scanner summaries | 282 |

Titan has one attribute (intensity) per channel, so the per-channel encoders map
1 -> 3 channels and skip LayerNorm (over a single channel it would output a constant);
the context layer (3 x 3 pooled features + 3 availability flags) keeps it.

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
