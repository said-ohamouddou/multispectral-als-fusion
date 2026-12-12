"""
Runner for Multi-Sensor Models with Learnable Fusion
=====================================================
Handles multi-sensor data format where each sample is a dict of 3 scanner point clouds.

The active HeliALSPerSensorDataset supplies keys
'sensor_{1550,1064,532}_{xyz,feats,rn,origin}'.
Legacy scanner-key dictionaries remain supported by the augmentation helpers.

Author: Said Ohamouddou
"""

from utils.training_metrics import ClassificationAccumulator, start_metrics, publish_evaluation

import os
import time
import math
import torch
import torch.nn as nn
from tqdm import tqdm

from tools import builder
from utils import dist_utils
from utils.logger import print_log
from utils.AverageMeter import AverageMeter
from tools.metrics_tracker import Acc_Metric, ValidationMetricsTracker

import numpy as np


# =============================================================================
# Multi-Sensor Augmentation
# =============================================================================

def augment_multisensor_batch(scanner_data, augmentation_type):
    """
    Apply augmentation to multi-sensor batch data.
    Applies the SAME random transform to all sensors for consistency.
    
    Args:
        scanner_data: dict with keys like 'sensor_{1550,1064,532}_{xyz,feats,rn}'
        augmentation_type: str or list of augmentation names
    
    Returns:
        Augmented scanner_data dict
    """
    if augmentation_type is None or augmentation_type == 'none':
        return scanner_data
    
    if isinstance(augmentation_type, str):
        augmentation_type = [augmentation_type]
    
    # Get batch size and device from first xyz tensor
    xyz_keys = [k for k in scanner_data.keys() if k.endswith('_xyz')]
    if not xyz_keys:
        return scanner_data
    
    first_xyz = scanner_data[xyz_keys[0]]
    batch_size = first_xyz.shape[0]
    device = first_xyz.device
    dtype = first_xyz.dtype
    
    # Generate random parameters once (shared across all sensors)
    for aug_name in augmentation_type:
        if aug_name == 'none':
            continue
        elif aug_name == 'translate':
            # Random translation: same offset for all sensors
            translations = (torch.rand(batch_size, 1, 3, device=device, dtype=dtype) * 2 - 1) * 0.2
            for key in xyz_keys:
                scanner_data[key] = scanner_data[key] + translations
        
        elif aug_name == 'scale':
            # Random scale: same factor for all sensors
            scales = torch.rand(batch_size, 1, 1, device=device, dtype=dtype) * 0.4 + 0.8  # [0.8, 1.2]
            for key in xyz_keys:
                scanner_data[key] = scanner_data[key] * scales
        
        elif aug_name == 'jitter':
            # Random jitter: independent noise per sensor (realistic sensor noise)
            sigma = 0.01
            clip = 0.05
            for key in xyz_keys:
                noise = torch.randn_like(scanner_data[key]) * sigma
                noise = torch.clamp(noise, -clip, clip)
                scanner_data[key] = scanner_data[key] + noise
        
        elif aug_name == 'z_rotate_tree' or aug_name == 'rotate_z':
            # Random Z-axis rotation: same angle for all sensors
            for i in range(batch_size):
                theta = torch.rand(1, device=device) * 2 * math.pi
                cos_t, sin_t = torch.cos(theta), torch.sin(theta)
                rot_matrix = torch.tensor([
                    [cos_t.item(), -sin_t.item(), 0],
                    [sin_t.item(), cos_t.item(), 0],
                    [0, 0, 1]
                ], device=device, dtype=dtype)
                
                for key in xyz_keys:
                    scanner_data[key][i] = torch.matmul(scanner_data[key][i], rot_matrix.T)
        
        elif aug_name == 'flip':
            # Random flip: same decision for all sensors
            for i in range(batch_size):
                if torch.rand(1).item() < 0.5:
                    for key in xyz_keys:
                        scanner_data[key][i, :, 0] = -scanner_data[key][i, :, 0]
                if torch.rand(1).item() < 0.5:
                    for key in xyz_keys:
                        scanner_data[key][i, :, 1] = -scanner_data[key][i, :, 1]
    
    return scanner_data


def _prepare_batch(data):
    """
    Prepare batch data for multi-sensor models.
    Handles both old and new data formats.
    
    Old format: (pts_dict, label) where pts_dict has keys '1550nm', '905nm', '532nm'
    New format: dict with keys 'sensor_{1550,1064,532}_{xyz,feats,rn}' and 'label'
    """
    if isinstance(data, tuple) and len(data) == 2:
        # Old format: (pts_dict, label)
        pts_dict, label = data
        label = label.cuda()
        scanner_data = {k: v.cuda() for k, v in pts_dict.items()}
    elif isinstance(data, dict):
        # New format: dict with sensor_* keys and label
        label = data['label']
        if isinstance(label, torch.Tensor):
            label = label.cuda()
        else:
            label = torch.tensor(label).cuda()
        scanner_data = {k: v.cuda() for k, v in data.items() if k != 'label'}
    else:
        raise ValueError(f"Unknown data format: {type(data)}")
    
    return scanner_data, label


def validate_multisensor(base_model, val_dataloader, epoch, args, config, 
                         metrics_tracker=None, logger=None):
    """Validation for multi-sensor models."""
    base_model.eval()
    json_meter = ClassificationAccumulator.for_loader(val_dataloader, config, evaluation=True)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(val_dataloader):
            scanner_data, label = _prepare_batch(data)
            
            ret = base_model(scanner_data)
            if isinstance(ret, (tuple, list)):
                ret = ret[0]
            
            json_meter.update(ret, label, sample_ids=model_ids if json_meter.deduplicate else None)
            pred = ret.argmax(-1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Selection metrics from the accumulator: gathered over all ranks and de-duplicated
    # (identical to the local values on one process).
    summary = publish_evaluation(args, 'val', json_meter)
    all_preds = np.asarray([r['prediction'] for r in json_meter.predictions])
    all_labels = np.asarray([r['label'] for r in json_meter.predictions])
    acc = summary['accuracy'] * 100
    balanced_acc = summary['balanced_accuracy'] * 100
    f1_macro = summary['f1_macro'] * 100
    kappa = summary['kappa']
    mcc = summary['mcc']
    
    metrics = Acc_Metric(acc)
    
    val_metrics_dict = {
        'val_acc': acc,
        'val_balanced_acc': balanced_acc,
        'val_f1_macro': f1_macro,
        'val_kappa': kappa,
        'val_mcc': mcc,
    }
    
    if metrics_tracker is not None:
        metrics_tracker.update(epoch, acc, balanced_acc, all_preds, all_labels)
    
    return metrics, val_metrics_dict


def test_multisensor(base_model, test_dataloader, args, config, logger=None):
    """Final test evaluation for multi-sensor models."""
    base_model.eval()
    json_meter = ClassificationAccumulator.for_loader(test_dataloader, config, evaluation=True)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(tqdm(test_dataloader, desc="Testing")):
            scanner_data, label = _prepare_batch(data)
            
            ret = base_model(scanner_data)
            if isinstance(ret, (tuple, list)):
                ret = ret[0]
            
            json_meter.update(ret, label, sample_ids=model_ids if json_meter.deduplicate else None)
            pred = ret.argmax(-1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    summary = publish_evaluation(args, 'test', json_meter)
    all_preds = np.asarray([r['prediction'] for r in json_meter.predictions])
    all_labels = np.asarray([r['label'] for r in json_meter.predictions])
    # Compute metrics from the same global sample set as JSON.
    acc = summary['accuracy'] * 100
    balanced_acc = summary['balanced_accuracy'] * 100
    f1_macro = summary['f1_macro'] * 100
    kappa = summary['kappa']
    mcc = summary['mcc']
    cm = np.asarray(summary["confusion_matrix"])
    
    return {
        'test_acc': acc,
        'test_balanced_acc': balanced_acc,
        'test_f1_macro': f1_macro,
        'test_kappa': kappa,
        'test_mcc': mcc,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels,
    }


def configure_fusion_augmentation(model, args, config):
    """'paper': per-scanner attribute augmentation before fusion (returned) and
    coordinate augmentation after fusion (installed on the wrapper, training only)."""
    name = args.augmentation if getattr(args, 'augmentation', None) is not None else config.get('augmentation', 'none')
    config.augmentation = name
    model.post_fusion_augment = None
    if name in (None, 'none'):
        return None
    if name != 'paper' or not hasattr(model, 'fusion'):
        raise ValueError(f'Augmentation {name!r} is not supported for this model')
    from datasets.data_transforms import PaperAugmentation16D, PaperSensorAttributeAugmentation
    params = dict(config.get('augmentation_params') or {})
    xyz_params = {k: v for k, v in params.items() if k.startswith('xyz_')}
    model.post_fusion_augment = PaperAugmentation16D(**xyz_params, attr_slice=None)
    return PaperSensorAttributeAugmentation(**{k: v for k, v in params.items() if k.startswith('attr_')})


def run_net(args, config):
    """Main training loop for multi-sensor models."""
    
    model_name = config.model.NAME
    logger = model_name if model_name else 'MultiSensorModel'
    
    # Build datasets
    (train_sampler, train_dataloader), (_, val_dataloader) = (
        builder.dataset_builder(args, config.dataset.train),
        builder.dataset_builder(args, config.dataset.val)
    )
    _, test_dataloader = builder.dataset_builder(args, config.dataset.test)
    
    # Build model
    base_model = builder.model_builder(config.model)
    
    # Get class info
    train_dataset = train_dataloader.dataset
    class_names = train_dataset.classes if hasattr(train_dataset, 'classes') else None
    num_classes = len(class_names) if class_names else config.model.get('num_classes', 9)
    
    val_metrics_tracker = ValidationMetricsTracker(num_classes, class_names=class_names)
    
    # Load pretrained weights if provided
    ckpts_path = args.ckpts if args.ckpts is not None else getattr(config, 'ckpts', None)
    start_epoch = 1
    resumed_best = None
    if args.resume:
        start_epoch, resumed_best = builder.resume_model(base_model, args, logger=logger)
    elif ckpts_path is not None:
        base_model.load_model_from_ckpt(ckpts_path)
        print_log(f'📂 Loaded pretrained model: {ckpts_path}', logger=logger)
    else:
        print_log('🆕 Training from scratch', logger=logger)
    
    # Move to GPU
    if args.use_gpu:
        base_model.to(args.local_rank)
    
    if args.distributed:
        if args.sync_bn:
            base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
        base_model = nn.parallel.DistributedDataParallel(
            base_model,
            device_ids=[args.local_rank % torch.cuda.device_count()]
        )
    else:
        base_model = nn.DataParallel(base_model).cuda()
    
    # Build optimizer and scheduler
    optimizer, scheduler = builder.build_opti_sche(base_model, config)
    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)
    
    augment_attributes = configure_fusion_augmentation(base_model.module, args, config)
    from utils.training_options import apply_class_weights
    apply_class_weights(base_model.module, config, train_dataset, logger=logger)

    # Print model info
    total_params = sum(p.numel() for p in base_model.module.parameters())
    trainable_params = sum(p.numel() for p in base_model.module.parameters() if p.requires_grad)
    print_log(f"📊 Parameters: {trainable_params/1e6:.2f}M trainable / {total_params/1e6:.2f}M total", logger=logger)
    
    print_log(f'DATA AUGMENTATION: {config.augmentation}'
              + (f' ({augment_attributes}; after fusion: {base_model.module.post_fusion_augment})'
                 if augment_attributes else ''), logger=logger)

    print_log(f"\n{'═' * 80}", logger=logger)
    print_log(f"🚀 Starting training: {config.max_epoch} epochs", logger=logger)
    print_log(f"   Train: {len(train_dataloader.dataset)} | Val: {len(val_dataloader.dataset)} | Test: {len(test_dataloader.dataset)}", logger=logger)
    print_log(f"{'═' * 80}\n", logger=logger)
    
    best_metrics = Acc_Metric(resumed_best if resumed_best is not None else 0.)
    best_epoch = 0
    json_history = start_metrics(args, config, base_model, train_dataloader, start_epoch)
    
    for epoch in range(start_epoch, config.max_epoch + 1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        
        base_model.train()
        losses = AverageMeter(['loss', 'acc'])
        epoch_start_time = time.time()
        epoch_learning_rates = [g['lr'] for g in optimizer.param_groups]
        json_train = ClassificationAccumulator.for_loader(train_dataloader, config)
        json_history.last_evaluation.pop('val', None)
        
        batch_pbar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch:3d}/{config.max_epoch}",
            ncols=100,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        accumulation = int(config.get('step_per_update', 1))
        num_iter = 0
        optimizer.zero_grad()
        for idx, (taxonomy_ids, model_ids, data) in enumerate(batch_pbar):
            scanner_data, label = _prepare_batch(data)
            if augment_attributes is not None:
                scanner_data = augment_attributes(scanner_data)
            
            
            # Set epoch for models with fusion freezing
            if hasattr(base_model.module, 'set_epoch'):
                base_model.module.set_epoch(epoch)
            
            # Forward pass
            ret = base_model(scanner_data)
            
            if isinstance(ret, (tuple, list)):
                aux_loss = ret[1] if len(ret) > 1 else None
                ret = ret[0]
            else:
                aux_loss = None
            
            # Compute loss
            loss, acc = base_model.module.get_loss_acc(ret, label)
            
            if aux_loss is not None:
                loss = loss + aux_loss
            
            json_train.update(ret, label, loss=loss)

            # Backward pass; gradients are averaged over step_per_update batches
            (loss / accumulation).backward()
            num_iter += 1
            if num_iter == accumulation:
                if config.get('grad_norm_clip') is not None:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.grad_norm_clip)
                optimizer.step()
                optimizer.zero_grad()
                num_iter = 0
            
            # Update metrics
            if args.distributed:
                loss = dist_utils.reduce_tensor(loss, args)
                acc = dist_utils.reduce_tensor(acc, args)
            
            losses.update([loss.item(), acc.item()])
            batch_pbar.set_postfix({'loss': f'{losses.avg(0):.4f}', 'acc': f'{losses.avg(1):.1f}%'})
        
        if num_iter > 0:  # leftover accumulated batches at the end of the epoch
            # The last group may contain fewer than the configured microbatches.
            for parameter in base_model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(accumulation / num_iter)
            if config.get('grad_norm_clip') is not None:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.grad_norm_clip)
            optimizer.step()
            optimizer.zero_grad()

        # Update scheduler
        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        
        # Validation
        if epoch % args.val_freq == 0:
            metrics, val_metrics_dict = validate_multisensor(
                base_model, val_dataloader, epoch, args, config,
                val_metrics_tracker, logger=logger
            )
            
            val_metrics_tracker.update_history(
                epoch=epoch,
                train_loss=losses.avg(0),
                train_acc=losses.avg(1),
                val_acc=val_metrics_dict['val_acc'],
                val_balanced_acc=val_metrics_dict['val_balanced_acc'],
                val_f1_macro=val_metrics_dict['val_f1_macro'],
                val_kappa=val_metrics_dict['val_kappa'],
                val_mcc=val_metrics_dict['val_mcc'],
            )
            
            # Check if best
            if metrics.better_than(best_metrics):
                best_metrics = metrics
                best_epoch = epoch
                
                # Save best model
                builder.save_checkpoint(
                    base_model, optimizer, epoch, metrics, best_metrics,
                    'ckpt-best', args, logger=logger
                )
            
            lr = optimizer.param_groups[0]['lr']
            print_log(
                f"Epoch {epoch:3d} | Train Loss: {losses.avg(0):.4f} | "
                f"Train Acc: {losses.avg(1):.1f}% | Val Acc: {val_metrics_dict['val_acc']:.1f}% | "
                f"Val Bal: {val_metrics_dict['val_balanced_acc']:.1f}% | LR: {lr:.6f}",
                logger=logger
            )
    
        builder.save_checkpoint(base_model, optimizer, epoch, best_metrics, best_metrics,
                                'ckpt-last', args, logger=logger)

        json_history.record_epoch(epoch, json_train.compute(), json_history.last_evaluation.get('val'),
                                  epoch_learning_rates, time.time() - epoch_start_time,
                                  selected_best=(best_epoch == epoch and 'val' in json_history.last_evaluation))

    print_log(f"\n{'═' * 80}", logger=logger)
    print_log(f"✅ Training complete! Best val acc: {best_metrics.acc:.2f}% at epoch {best_epoch}", logger=logger)
    
    # Final test evaluation
    print_log(f"\n🧪 Running final test evaluation...", logger=logger)
    
    # Load best model
    best_ckpt = os.path.join(args.experiment_path, 'ckpt-best.pth')
    if os.path.exists(best_ckpt):
        state_dict = torch.load(best_ckpt, weights_only=False)
        best_epoch = state_dict.get('epoch', best_epoch)
        # Handle both distributed and non-distributed checkpoints
        ckpt_state = state_dict['base_model']
        if args.distributed:
            # Remove 'module.' prefix if present in checkpoint but loading to module
            ckpt_state = {k.replace('module.', ''): v for k, v in ckpt_state.items()}
            base_model.module.load_state_dict(ckpt_state)
        else:
            base_model.load_state_dict(ckpt_state)
        print_log(f"📂 Loaded best model from epoch {state_dict['epoch']}", logger=logger)
    
    test_results = test_multisensor(base_model, test_dataloader, args, config, logger=logger)
    
    print_log(f"\n{'═' * 80}", logger=logger)
    print_log(f"📊 FINAL TEST RESULTS", logger=logger)
    print_log(f"{'═' * 80}", logger=logger)
    print_log(f"  Test Accuracy:          {test_results['test_acc']:.2f}%", logger=logger)
    print_log(f"  Test Balanced Accuracy: {test_results['test_balanced_acc']:.2f}%", logger=logger)
    print_log(f"  Test F1 (macro):        {test_results['test_f1_macro']:.2f}%", logger=logger)
    print_log(f"  Test Kappa:             {test_results['test_kappa']:.4f}", logger=logger)
    print_log(f"  Test MCC:               {test_results['test_mcc']:.4f}", logger=logger)
    print_log(f"{'═' * 80}\n", logger=logger)
    
    json_history.finish(checkpoint=best_ckpt if os.path.exists(best_ckpt) else 'last_in_memory',
                        checkpoint_epoch=best_epoch if os.path.exists(best_ckpt) else epoch)

    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return test_results

    # Save results
    results_path = os.path.join(args.experiment_path, 'test_results.npz')
    np.savez(
        results_path,
        **test_results,
        best_val_acc=best_metrics.acc,
        best_epoch=best_epoch,
    )
    print_log(f"💾 Results saved to: {results_path}", logger=logger)
    
    return test_results
