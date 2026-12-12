"""Training options shared by the fixed and learnable-fusion runners."""
import numpy as np
import torch

from utils.logger import print_log


def build_training_augmentation(args, config):
    """Training-only augmentation: CLI --augmentation overrides the config key."""
    name = args.augmentation if getattr(args, 'augmentation', None) is not None else config.get('augmentation', 'none')
    config.augmentation = name
    if name in (None, 'none'):
        return None
    if name == 'paper':
        from datasets.data_transforms import PaperAugmentation16D
        return PaperAugmentation16D(**dict(config.get('augmentation_params') or {}))
    raise ValueError(f'Unknown augmentation: {name}')


def apply_class_weights(base_model, config, train_dataset, logger=None):
    """model.class_weights: 'inverse_frequency' (from training labels) or an explicit list."""
    setting = config.model.get('class_weights')
    if not setting:
        return
    if setting == 'inverse_frequency':
        counts = np.bincount(np.asarray(train_dataset.label), minlength=config.model.num_classes).astype(float)
        if (counts == 0).any():
            raise ValueError('Every class needs training samples for inverse-frequency weights')
        weights = counts.sum() / (len(counts) * counts)
    else:
        weights = np.asarray(setting, dtype=float)
        if len(weights) != config.model.num_classes or (weights <= 0).any():
            raise ValueError('class_weights must list one positive weight per class')
    # Attach the weights to the module whose get_loss_acc computes the loss. Only the
    # fusion wrapper delegates its loss (to its classifier); fixed models such as
    # PointTransformer v1-v3 also have an internal `backbone` (feature extractor)
    # that must NOT receive them.
    model = getattr(base_model, 'module', base_model)  # DataParallel / DDP
    loss_owner = model.backbone if hasattr(model, 'fusion') else model
    loss_owner.class_weights = torch.tensor(weights, dtype=torch.float32)
    print_log(f'CLASS WEIGHTS: {np.round(weights, 3).tolist()}', logger=logger)
