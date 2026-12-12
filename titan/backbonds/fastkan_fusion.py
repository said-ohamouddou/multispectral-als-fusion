"""FastKAN point encoders with masked, whole-tree cross-sensor context.

No spatial searches or index-wise alignment between independent scanner pools.
Output is normalized XYZ + LEARNED_WIDTH learned features + raw return number (B, sum(N), INPUT_DIM);
for Optech Titan 3 + 3 + 1 = 7.
"""
import torch
from torch import nn
from .torch_fast_kan import FastKANLayer
from .fusion import unit_sphere_normalize
from utils.helials_split import project_path
from utils.local_fusion_data import SENSORS, N_ATTRIBUTES, LEARNED_WIDTH, read_statistics


class FastKANSensorFusion(nn.Module):
    pad_features = 'zero'  # default for subclasses that do not call this __init__ (MLP, attention)

    def __init__(self, statistics_path, num_grids=4, residual_scale=0.1,
                 use_context=True, spline_weight_init_scale=0.05, pad_features='zero'):
        super().__init__()
        self._init_statistics(statistics_path)
        self.use_context = bool(use_context)
        # Padded rows repeat a real return of their channel (same xyz, attributes, return number).
        # 'zero' (all paper runs): padded rows leave the module with zero features.
        # 'copy' (padding-feature control, opt-in): padded rows are encoded like real rows and so
        # carry the features of the return they repeat; channel summaries still use real returns only.
        if pad_features not in ('zero', 'copy'):
            raise ValueError(f"pad_features must be 'zero' or 'copy', got {pad_features!r}")
        self.pad_features = pad_features
        kwargs = dict(num_grids=num_grids, spline_weight_init_scale=spline_weight_init_scale)
        W = LEARNED_WIDTH
        # Standardized scalar input: no LayerNorm (it would map a single value to a constant).
        self.encoders = nn.ModuleList([FastKANLayer(N_ATTRIBUTES, W, use_layernorm=N_ATTRIBUTES > 1, **kwargs)
                                       for _ in SENSORS])
        if self.use_context:
            # 3 x W pooled features, plus 3 scanner-availability flags.
            self.context = FastKANLayer(len(SENSORS) * W + len(SENSORS), W, **kwargs)
            self.gate = nn.Linear(2 * W, W)
            nn.init.zeros_(self.gate.bias)
            self.alpha = nn.Parameter(torch.tensor(float(residual_scale)))

    def _init_statistics(self, statistics_path):
        stats = read_statistics(project_path(statistics_path))
        self.statistics_manifest_sha256 = stats['manifest_sha256']
        self.statistics_path = str(project_path(statistics_path))
        self.register_buffer('feature_mean', torch.tensor([stats['sensors'][s]['mean'] for s in SENSORS], dtype=torch.float32))
        self.register_buffer('feature_std', torch.tensor([stats['sensors'][s]['std'] for s in SENSORS], dtype=torch.float32))

    def _context_features(self, features, summaries, availability):
        available = torch.cat(availability, dim=-1).to(features.dtype)
        context = self.context(torch.cat(summaries + [available], dim=-1))
        context = context * available.any(dim=-1, keepdim=True).to(context.dtype)
        return context[:, None, :].expand(-1, features.shape[1], -1)

    def forward(self, batch):
        xyz = [batch[f'sensor_{s}_xyz'] for s in SENSORS]
        masks = [(batch[f'sensor_{s}_origin'] > 0.5) for s in SENSORS]
        hidden, summaries, availability, outputs = [], [], [], []
        for i, sensor in enumerate(SENSORS):
            features = batch[f'sensor_{sensor}_feats']
            x = (features - self.feature_mean[i]) / self.feature_std[i]
            if self.pad_features == 'copy':
                # Rows of a channel without any real return (borrowed coordinates) stay zero.
                present = masks[i].any(dim=1, keepdim=True).expand_as(masks[i])
                x = torch.where(present, x, torch.zeros_like(x))
                h = self.encoders[i](x) * present.to(x.dtype)
                outputs.append(present)
            else:
                # LayerNorm is pointwise, so invalid rows cannot alter valid rows.
                x = torch.where(masks[i], x, torch.zeros_like(x))
                h = self.encoders[i](x) * masks[i].to(x.dtype)
                outputs.append(masks[i])
            count = masks[i].sum(dim=1).to(h.dtype)
            hidden.append(h)
            summaries.append((h * masks[i].to(h.dtype)).sum(dim=1) / count.clamp_min(1))
            availability.append(count > 0)
        features = torch.cat(hidden, dim=1)
        mask = torch.cat(outputs, dim=1).to(features.dtype)
        if self.use_context:
            broadcast = self._context_features(features, summaries, availability)
            gate = torch.sigmoid(self.gate(torch.cat([features, broadcast], dim=-1)))
            features = (features + self.alpha * gate * broadcast) * mask
        rn = torch.cat([batch[f'sensor_{s}_rn'] for s in SENSORS], dim=1)
        return torch.cat([unit_sphere_normalize(torch.cat(xyz, dim=1)), features, rn], dim=-1)

    def get_param_groups(self, lr_backbone=1e-3, lr_ratio=0.1):
        return [{'params': self.parameters(), 'lr': lr_backbone * lr_ratio, 'name': 'fastkan_fusion'}]


class PerScannerInput(FastKANSensorFusion):
    """Ablation: per-scanner input without learned fusion (no parameters).

    Same inputs, standardization and masking as the fusion modules, but no learned
    mapping and no cross-scanner context: each point keeps its own scanner's
    standardized attributes in that scanner's channels (attribute-major order, as in
    the fixed data); the other scanners' channels are zero. Output (B, sum(N), INPUT_DIM).
    """
    def __init__(self, statistics_path):
        nn.Module.__init__(self)
        self._init_statistics(statistics_path)
        self.use_context = False

    def forward(self, batch):
        xyz = [batch[f'sensor_{s}_xyz'] for s in SENSORS]
        features = []
        for i, sensor in enumerate(SENSORS):
            mask = batch[f'sensor_{sensor}_origin'] > 0.5
            x = (batch[f'sensor_{sensor}_feats'] - self.feature_mean[i]) / self.feature_std[i]
            x = torch.where(mask, x, torch.zeros_like(x))
            slots = x.new_zeros(*x.shape[:-1], N_ATTRIBUTES * len(SENSORS))
            slots[..., i::len(SENSORS)] = x  # channels a * 3 + i, a indexes SENSOR_ATTRIBUTES
            features.append(slots)
        rn = torch.cat([batch[f'sensor_{s}_rn'] for s in SENSORS], dim=1)
        return torch.cat([unit_sphere_normalize(torch.cat(xyz, dim=1)), torch.cat(features, dim=1), rn], dim=-1)

    def get_param_groups(self, lr_backbone=1e-3, lr_ratio=0.1):
        return []
