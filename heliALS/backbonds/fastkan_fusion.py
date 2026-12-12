"""FastKAN point encoders with masked, whole-tree cross-sensor context.

No spatial searches or index-wise alignment between independent scanner pools.
Output is normalized XYZ + 12 learned features + raw return number (B, sum(N),16).
"""
import torch
from torch import nn
from .torch_fast_kan import FastKANLayer
from .fusion import unit_sphere_normalize
from utils.helials_split import project_path
from utils.local_fusion_data import SENSORS, read_statistics


class FastKANSensorFusion(nn.Module):
    def __init__(self, statistics_path, num_grids=4, residual_scale=0.1,
                 use_context=True, spline_weight_init_scale=0.05):
        super().__init__()
        self._init_statistics(statistics_path)
        self.use_context = bool(use_context)
        kwargs = dict(num_grids=num_grids, spline_weight_init_scale=spline_weight_init_scale)
        self.encoders = nn.ModuleList([FastKANLayer(4, 12, **kwargs) for _ in SENSORS])
        if self.use_context:
            # 3 x 12 pooled features, plus 3 scanner-availability flags.
            self.context = FastKANLayer(39, 12, **kwargs)
            self.gate = nn.Linear(24, 12)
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
        hidden, summaries, availability = [], [], []
        for i, sensor in enumerate(SENSORS):
            features = batch[f'sensor_{sensor}_feats']
            x = (features - self.feature_mean[i]) / self.feature_std[i]
            # LayerNorm is pointwise, so invalid rows cannot alter valid rows.
            x = torch.where(masks[i], x, torch.zeros_like(x))
            h = self.encoders[i](x) * masks[i].to(x.dtype)
            count = masks[i].sum(dim=1).to(h.dtype)
            hidden.append(h)
            summaries.append(h.sum(dim=1) / count.clamp_min(1))
            availability.append(count > 0)
        features = torch.cat(hidden, dim=1)
        mask = torch.cat(masks, dim=1).to(features.dtype)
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
    mapping and no cross-scanner context: each point keeps its own scanner's 4
    standardized attributes in that scanner's channels (attribute-major order, as in
    the fixed 16D data); the other scanners' channels are zero. Output (B, sum(N), 16).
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
            slots = x.new_zeros(*x.shape[:-1], 4 * len(SENSORS))
            slots[..., i::len(SENSORS)] = x  # channels a * 3 + i, a = intensity, amplitude, reflectance, deviation
            features.append(slots)
        rn = torch.cat([batch[f'sensor_{s}_rn'] for s in SENSORS], dim=1)
        return torch.cat([unit_sphere_normalize(torch.cat(xyz, dim=1)), torch.cat(features, dim=1), rn], dim=-1)

    def get_param_groups(self, lr_backbone=1e-3, lr_ratio=0.1):
        return []
