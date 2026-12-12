"""
LIDARLearn Models Package — Classification only (Optech Titan 7D)

Cleaned up to keep only classification backbones that natively or easily
support N-D point cloud features. SSL/PEFT backbones (PointMAE, PointBERT,
PointGPT, PointM2AE, ACT, Recon, PCPMAE, IDPT, DAPT, PPT, PointGST) and
all segmentation modules have been removed.

Every backbone import is wrapped in `_safe_import`: a missing optional CUDA
extension (pointops, torch_scatter, spconv, index_max, pointnet2_ops, ...)
emits a warning and skips that backbone, rather than crashing the whole
package import.
"""
import warnings
from importlib import import_module
from .build import build_model_from_cfg, MODELS


def _safe_import(module_path):
    """Import a model module, warn on failure (missing CUDA extension)."""
    try:
        import_module(module_path)
    except Exception as e:
        warnings.warn(
            f"Could not import {module_path}: {e.__class__.__name__}: {e}. "
            f"Install the required extension to use this model.",
            stacklevel=2,
        )


# --- Supervised classification backbones ---
_safe_import(__name__ + ".pointnet.pointnet")
_safe_import(__name__ + ".pointnet2.pointnet2")                     # pointnet2_ops
_safe_import(__name__ + ".pointtransformer.pointtransformer")        # pointops
_safe_import(__name__ + ".pointtransformerv2.pointtransformerv2")    # pointops

from .with_fusion import BackboneWithFusion

__all__ = ["MODELS", "build_model_from_cfg", "BackboneWithFusion"]
