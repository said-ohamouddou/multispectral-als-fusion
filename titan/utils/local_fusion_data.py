"""Data contracts shared by local-fusion preparation and loading."""
import hashlib
import json
from pathlib import Path
import numpy as np

# Optech Titan: three channels (user_data 1/2/3), one attribute per channel
# (range-corrected intensity), as in the benchmark paper's Titan models.
SENSORS = ('1550', '1064', '532')
SENSOR_ATTRIBUTES = ('intensity',)
N_ATTRIBUTES = len(SENSOR_ATTRIBUTES)          # per-scanner attributes (HeliALS project: 4)
LEARNED_WIDTH = N_ATTRIBUTES * len(SENSORS)    # fused radiometric channels = fixed-input radiometric width (3)
INPUT_DIM = 3 + LEARNED_WIDTH + 1              # xyz + radiometric + return number = 7


def candidate_mask(xyz, feats, rn, origin):
    """Repair legacy shuffled padding; retain one copy of each real measurement.

    The existing preprocessor marks a wholly borrowed scanner with all zeros.
    Otherwise its pool consists of real measurements, possibly repeated. Its
    per-row masks are unreliable after padding shuffles, so reconstruct unique
    measurements from the stored XYZ/features/return number tuples. This policy
    is specific to the project's per_sensor_v2_zero_skip format.
    """
    if not np.isfinite(xyz).all() or not np.isfinite(feats).all() or not np.isfinite(rn).all():
        raise ValueError('Nonfinite per-sensor input; regenerate preprocessing data')
    if not np.isfinite(origin).all() or not np.isin(origin, [0, 1]).all():
        raise ValueError('Origin masks must contain only zero and one')
    mask = np.zeros((len(xyz), 1), dtype=np.float32)
    if np.any(origin):
        _, indices = np.unique(np.concatenate([xyz, feats, rn], axis=1), axis=0, return_index=True)
        mask[indices] = 1
    return mask


def manifest_hash(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def read_statistics(path):
    stats = json.loads(Path(path).read_text())
    if stats.get('version') != 1 or stats.get('fit_subset') != 'train':
        raise ValueError('Local fusion requires version-1 training-only statistics')
    for sensor in SENSORS:
        entry = stats['sensors'][sensor]
        mean, std = np.asarray(entry['mean']), np.asarray(entry['std'])
        if mean.shape != (N_ATTRIBUTES,) or std.shape != (N_ATTRIBUTES,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError(f'Invalid normalization statistics for sensor {sensor}')
    return stats
