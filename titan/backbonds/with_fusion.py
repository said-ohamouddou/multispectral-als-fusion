"""Compose the shared fusion front end with any registered classifier."""
from collections.abc import Mapping
import warnings

import torch
from torch import nn

from .build import MODELS
from .fastkan_fusion import FastKANSensorFusion, PerScannerInput
from .mlp_attention_fusion import MLPSensorFusion, AttentionSensorFusion
from utils.local_fusion_data import SENSORS, N_ATTRIBUTES, LEARNED_WIDTH


class Config(dict):
    """Support both config.field and config.get used by the backbones."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _config(value):
    return Config(value if isinstance(value, Mapping) else vars(value))


@MODELS.register_module()
class BackboneWithFusion(nn.Module):
    """Per-sensor dictionary -> fusion -> (B, N, C) -> classifier logits.

    Config contains `backbone` (its normal model config), `fusion` with
    type fastkan, mlp or attention (parameter-matched), and optional
    freeze_fusion_epochs. The backbone receives channels_input = INPUT_DIM (Titan: 7).
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = _config(config)
        backbone_cfg = _config(self.config['backbone'])
        if backbone_cfg['NAME'] == 'BackboneWithFusion':
            raise ValueError('Nested fusion wrappers are not supported')
        fusion_cfg = _config(self.config.get('fusion', {}))
        radiometric = int(fusion_cfg.get('out_radiometric', LEARNED_WIDTH))
        if radiometric != LEARNED_WIDTH:
            raise ValueError(f'Fusion modules produce exactly {LEARNED_WIDTH} learned feature channels')
        self.input_dim = radiometric + 4
        for key in ('channels_input', 'input_channels', 'input_dim'):
            if key in backbone_cfg and backbone_cfg[key] != self.input_dim:
                raise ValueError(f'backbone.{key} must equal fusion output width {self.input_dim}')
        backbone_cfg['channels_input'] = self.input_dim
        backbone_cfg.setdefault('num_classes', self.config.get('num_classes', 9))
        if 'num_classes' in self.config and self.config['num_classes'] != backbone_cfg['num_classes']:
            raise ValueError('Wrapper and backbone num_classes must agree')
        self.num_classes = backbone_cfg['num_classes']
        fusion_type = fusion_cfg.get('type')
        if fusion_type not in ('fastkan', 'mlp', 'attention', 'none'):
            raise ValueError(f"model.fusion.type must be fastkan, mlp, attention or none, got {fusion_type!r}")
        pad_features = fusion_cfg.get('pad_features', 'zero')  # padding-feature control: 'copy'
        if pad_features != 'zero' and fusion_type != 'fastkan':
            raise ValueError('pad_features other than zero is implemented for FastKAN fusion only')
        if fusion_type == 'none':  # ablation: per-scanner input, no learned fusion
            if not fusion_cfg.get('statistics_path'):
                raise ValueError('Per-scanner input requires training-only statistics_path')
            self.fusion = PerScannerInput(fusion_cfg['statistics_path'])
        elif fusion_type == 'fastkan':
            if not fusion_cfg.get('statistics_path'):
                raise ValueError('FastKAN fusion requires training-only statistics_path')
            self.fusion = FastKANSensorFusion(
                fusion_cfg['statistics_path'], num_grids=int(fusion_cfg.get('num_grids', 4)),
                residual_scale=float(fusion_cfg.get('residual_scale', 0.1)),
                use_context=fusion_cfg.get('use_context', True),
                spline_weight_init_scale=float(fusion_cfg.get('spline_weight_init_scale', 0.05)),
                pad_features=pad_features)
        elif fusion_type in ('mlp', 'attention'):
            if not fusion_cfg.get('statistics_path'):
                raise ValueError('MLP/attention fusion requires training-only statistics_path')
            if not fusion_cfg.get('use_context', True):
                raise ValueError('The matched MLP/attention baselines require context')
            common = dict(statistics_path=fusion_cfg['statistics_path'],
                          encoder_hidden=int(fusion_cfg.get('encoder_hidden', 5)),
                          residual_scale=float(fusion_cfg.get('residual_scale', 0.1)))
            if fusion_type == 'mlp':
                self.fusion = MLPSensorFusion(**common, context_hidden=int(fusion_cfg.get('context_hidden', 8)))
            else:
                self.fusion = AttentionSensorFusion(**common,
                    attention_heads=int(fusion_cfg.get('attention_heads', 3)),
                    feedforward_hidden=int(fusion_cfg.get('feedforward_hidden', 17)))
        else:
            raise ValueError(f'Unknown fusion type: {fusion_type}')
        self.backbone = MODELS.build(backbone_cfg, **kwargs)
        self.freeze_fusion_epochs = int(self.config.get('freeze_fusion_epochs', 0))
        self._fusion_frozen = False

    def _fuse(self, batch):
        if not isinstance(batch, Mapping):
            raise TypeError('Fusion expects a per-sensor dictionary, not a static fixed-input tensor')
        batch_size = None
        for sensor in SENSORS:
            n = None
            for field, width in (('xyz', 3), ('feats', N_ATTRIBUTES), ('rn', 1), ('origin', 1)):
                key = f'sensor_{sensor}_{field}'
                if key not in batch:
                    raise KeyError(f'Missing {key}; use preprocessing/preprocess_paper_fixed.py (sensors stage) output')
                tensor = batch[key]
                if tensor.ndim != 3 or tensor.shape[-1] != width:
                    raise ValueError(f'{key} must have shape (B, N, {width})')
                if batch_size is None:
                    batch_size = tensor.shape[0]
                if n is None:
                    n = tensor.shape[1]
                if tensor.shape[:2] != (batch_size, n) or n == 0:
                    raise ValueError(f'Inconsistent or empty dimensions for {key}')
        return self.fusion(batch).contiguous()

    def forward(self, batch):
        fused = self._fuse(batch)
        # Optional training-only coordinate augmentation of the fused cloud, set by
        # the runner; the fusion module has already normalized XYZ to the unit sphere.
        augment = getattr(self, 'post_fusion_augment', None)
        if self.training and augment is not None:
            fused = augment(fused)
        return self.backbone(fused)

    def forward_features(self, batch):
        return self.backbone.forward_features(self._fuse(batch))

    def get_loss_acc(self, pred, gt, **kwargs):
        # Preserve the selected backbone's loss contract.
        return self.backbone.get_loss_acc(pred, gt, **kwargs)

    def set_epoch(self, epoch):
        """One-based epochs: freeze the first K epochs, including BN statistics."""
        self._fusion_frozen = 1 <= epoch <= self.freeze_fusion_epochs
        self.fusion.requires_grad_(not self._fusion_frozen)
        self.fusion.train(self.training and not self._fusion_frozen)

    def train(self, mode=True):
        super().train(mode)
        if self._fusion_frozen:
            self.fusion.eval()
        return self

    def get_param_groups(self, lr_backbone=1e-3, lr_fusion_ratio=0.1):
        return self.fusion.get_param_groups(lr_backbone, lr_fusion_ratio) + [
            {'params': self.backbone.parameters(), 'lr': lr_backbone, 'name': 'backbone'}
        ]

    def load_model_from_ckpt(self, ckpt_path):
        """Load matching full-wrapper or plain-backbone weights; report skips."""
        if not ckpt_path:
            return
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        state = checkpoint.get('base_model', checkpoint.get('model', checkpoint))
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        own = self.state_dict()
        fusion_keys = {k for k in state if k.startswith('fusion.')}
        if fusion_keys and fusion_keys != {k for k in own if k.startswith('fusion.')}:
            raise ValueError('Full checkpoint uses a different fusion architecture or mode; '
                             'start a fresh run or explicitly provide plain backbone weights')
        # A plain backbone can itself contain a submodule named 'backbone'.
        # Choose the interpretation with the most matching keys and shapes.
        candidates = [state, {'backbone.' + k: v for k, v in state.items()}]
        matches = [{k: v for k, v in candidate.items()
                    if k in own and hasattr(v, 'shape') and v.shape == own[k].shape}
                   for candidate in candidates]
        matched = max(matches, key=len)
        if not matched:
            raise ValueError('Checkpoint contains no compatible model parameters')
        result = self.load_state_dict(matched, strict=False)
        if len(matched) != len(state) or result.missing_keys:
            warnings.warn(f'Loaded {len(matched)}/{len(state)} checkpoint tensors; '
                          f'{len(result.missing_keys)} model tensors retain initialization', stacklevel=2)
        return result
