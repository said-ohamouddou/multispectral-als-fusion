"""
Training Runner with Test Set Evaluation
Trains on train set, validates on val set to select best model,
then evaluates final results on test set (like CV fold format).
"""

from utils.training_metrics import ClassificationAccumulator, start_metrics, publish_evaluation

import torch
import torch.nn as nn
from tools import builder
from utils import dist_utils
import time
from utils.logger import get_logger, print_log
from utils.AverageMeter import AverageMeter
import os
from tqdm import tqdm
import numpy as np

from .metrics_tracker import Acc_Metric, ValidationMetricsTracker
from .validation import validate
from utils.training_options import build_training_augmentation, apply_class_weights


def apply_model_specific_freezing(base_model, config, logger=None):
    """Apply model-specific parameter freezing based on original fine-tuner behavior."""
    model_name = config.model.NAME
    model_type = config.model.get('type', None)
    model_upper = model_name.upper().replace('-', '_')
    
    if model_upper in ['PPT', 'POINTGPT_PPT'] and model_type == "pos":
        for name, param in base_model.named_parameters():
            if 'cls' in name or 'prompt' in name or 'first_conv' in name or 'pos_embed' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        if logger:
            print_log(f"🔒 [{model_name}] Prompt tuning: only training cls, prompt, first_conv, pos_embed", logger=logger)
        return base_model
    
    if model_upper in ['IDPT', 'POINTGPT_IDPT'] and model_type == "idpt":
        for name, param in base_model.named_parameters():
            if 'cls' in name or 'prompt' in name or 'pos_embed' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        if logger:
            print_log(f"🔒 [{model_name}] IDPT tuning: only training cls, prompt, pos_embed", logger=logger)
        return base_model
    
    if model_upper == 'PCP' and model_type != "full":
        for name, param in base_model.named_parameters():
            if 'cls' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        if logger:
            print_log(f"🔒 [{model_name}] Linear probing: only training cls head", logger=logger)
        return base_model
    
    if model_upper == 'RECON' and model_type != "full":
        for name, param in base_model.named_parameters():
            if 'cls' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        if logger:
            print_log(f"🔒 [{model_name}] Linear probing: only training cls head", logger=logger)
        return base_model
    
    for param in base_model.parameters():
        param.requires_grad = True
    if logger:
        print_log(f"🔓 [{model_name}] Full fine-tuning: training all parameters", logger=logger)
    
    return base_model


def format_metrics_table(metrics_dict, title="Metrics"):
    """Format metrics as a compact table string."""
    lines = []
    lines.append(f"┌{'─' * 58}┐")
    lines.append(f"│ {title:^56} │")
    lines.append(f"├{'─' * 28}┬{'─' * 29}┤")
    
    items = list(metrics_dict.items())
    for i in range(0, len(items), 2):
        if i + 1 < len(items):
            k1, v1 = items[i]
            k2, v2 = items[i + 1]
            lines.append(f"│ {k1:<12}: {v1:>12} │ {k2:<12}: {v2:>12} │")
        else:
            k1, v1 = items[i]
            lines.append(f"│ {k1:<12}: {v1:>12} │{' ' * 29}│")
    
    lines.append(f"└{'─' * 28}┴{'─' * 29}┘")
    return '\n'.join(lines)


def evaluate_on_test_set(base_model, test_dataloader, args, config, class_names, logger=None):
    """Evaluate model on test set and return comprehensive metrics."""
    from sklearn.metrics import (
        classification_report, confusion_matrix
    )
    
    base_model.eval()
    json_meter = ClassificationAccumulator.for_loader(test_dataloader, config, evaluation=True)
    test_pred = []
    test_label = []
    
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(tqdm(test_dataloader, desc="Testing", leave=False)):
            points = data[0].cuda()
            label = data[1].cuda()
            logits = base_model(points)
            
            if isinstance(logits, (tuple, list)) and len(logits) > 1:
                logits = logits[0]
                
            target = label.view(-1)
            json_meter.update(logits, label, sample_ids=model_ids if json_meter.deduplicate else None)
            pred = logits.argmax(-1).view(-1)
            test_pred.append(pred.detach())
            test_label.append(target.detach())
            
        summary = publish_evaluation(args, 'test', json_meter)
        test_pred_np = np.asarray([r['prediction'] for r in json_meter.predictions])
        test_label_np = np.asarray([r['label'] for r in json_meter.predictions])

        acc = summary['accuracy'] * 100.
        balanced_acc = summary['balanced_accuracy'] * 100.
        f1_macro = summary['f1_macro'] * 100.
        f1_weighted = summary['f1_weighted'] * 100.
        precision_macro = summary['precision_macro'] * 100.
        precision_weighted = summary['precision_weighted'] * 100.
        recall_macro = summary['recall_macro'] * 100.
        recall_weighted = summary['recall_weighted'] * 100.
        kappa = summary['kappa']
        mcc = summary['mcc']
        
        report = classification_report(
            test_label_np, test_pred_np,
            labels=np.arange(len(class_names)), target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        
        cm = confusion_matrix(test_label_np, test_pred_np, labels=np.arange(len(class_names)))
        
        if args.distributed:
            torch.cuda.synchronize()
    
    return {
        'accuracy': acc,
        'balanced_acc': balanced_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted,
        'kappa': kappa,
        'mcc': mcc,
        'per_class_report': report,
        'confusion_matrix': cm,
        'predictions': test_pred_np,
        'labels': test_label_np,
    }


def run_net(args, config):
    logger = get_logger(args.log_name)
    
    base_model_name = config.model.get('base_model', None)
    finetuning_strategy = config.model.get('finetuning_strategy', None)
    init_source = config.model.get('init_source', None)
    
    if base_model_name and finetuning_strategy:
        model_name = f"{base_model_name}:{finetuning_strategy}"
    else:
        model_name = config.model.NAME
    
    if init_source:
        model_name = f"{model_name} [{init_source}]"
    
    dataset_name = config.dataset.train._base_.NAME
    
    header = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    POINT CLOUD CLASSIFICATION (TEST EVAL)                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Model: {model_name:<68} ║
║  Dataset: {dataset_name:<66} ║
║  Mode: Train→Val (selection) → Test (final results)                         ║
╚══════════════════════════════════════════════════════════════════════════════╝"""
    print_log(header, logger=logger)
    
    # Build datasets: train, val, test
    (train_sampler, train_dataloader), (_, val_dataloader) = (
        builder.dataset_builder(args, config.dataset.train),
        builder.dataset_builder(args, config.dataset.val)
    )
    _, test_dataloader = builder.dataset_builder(args, config.dataset.test)
    
    base_model = builder.model_builder(config.model)
    base_model = apply_model_specific_freezing(base_model, config, logger=logger)

    augment = build_training_augmentation(args, config)
    print_log(f'DATA AUGMENTATION: {augment if augment else "NONE"}', logger=logger)
    apply_class_weights(base_model, config, train_dataloader.dataset, logger=logger)

    start_epoch = 1  # Match the learnable-fusion runner: epochs 1..max_epoch.
    best_metrics = Acc_Metric(0.)
    metrics = Acc_Metric(0.)
    
    train_dataset = train_dataloader.dataset
    class_names = train_dataset.classes if hasattr(train_dataset, 'classes') else None
    num_classes = len(class_names) if class_names else config.model.get('num_classes', 9)
    
    val_metrics_tracker = ValidationMetricsTracker(num_classes, class_names=class_names)

    if args.resume:
        start_epoch, best_metric = builder.resume_model(base_model, args, logger=logger)
        best_metrics = Acc_Metric(best_metric)
    else:
        # Check args first, then config for pretrained weights
        ckpts_path = args.ckpts if args.ckpts is not None else getattr(config, 'ckpts', None)
        if ckpts_path is not None:
            base_model.load_model_from_ckpt(ckpts_path)
            print_log(f'📂 Loaded pretrained model: {ckpts_path}', logger=logger)
        else:
            print_log('🆕 Training from scratch', logger=logger)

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
    
    optimizer, scheduler = builder.build_opti_sche(base_model, config)

    total_params = sum(p.numel() for p in base_model.module.parameters())
    trainable_params = sum(p.numel() for p in base_model.module.parameters() if p.requires_grad)
    print_log(f"📊 Parameters: {trainable_params/1e6:.2f}M trainable / {total_params/1e6:.2f}M total ({100*trainable_params/total_params:.1f}%)", logger=logger)

    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)

    print_log(f"\n{'═' * 80}", logger=logger)
    print_log(f"🚀 Starting training: {config.max_epoch} epochs", logger=logger)
    print_log(f"   Train: {len(train_dataloader.dataset)} | Val: {len(val_dataloader.dataset)} | Test: {len(test_dataloader.dataset)}", logger=logger)
    print_log(f"{'═' * 80}\n", logger=logger)

    json_history = start_metrics(args, config, base_model, train_dataloader, start_epoch)
    epoch_times = []
    best_val_epoch = 0

    epoch_pbar = tqdm(
        range(start_epoch, config.max_epoch + 1),
        desc="Training",
        unit="epoch",
        ncols=100,
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
    )
    
    base_model.zero_grad()
    for epoch in epoch_pbar:
        if args.distributed:
            train_sampler.set_epoch(epoch)
        base_model.train()

        epoch_start_time = time.time()
        epoch_learning_rates = [g['lr'] for g in optimizer.param_groups]
        losses = AverageMeter(['loss', 'acc'])
        json_train = ClassificationAccumulator.for_loader(train_dataloader, config)
        json_history.last_evaluation.pop('val', None)
        num_iter = 0

        batch_pbar = tqdm(
            train_dataloader,
            desc=f"  Epoch {epoch:3d}",
            leave=False,
            ncols=100,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )

        for idx, (taxonomy_ids, model_ids, data) in enumerate(batch_pbar):
            num_iter += 1
            points = data[0].cuda()
            label = data[1].cuda()
            if augment is not None:
                points = augment(points)
            ret = base_model(points)

            if isinstance(ret, (tuple, list)):
                loss1 = ret[1] if len(ret) > 1 else None
                ret = ret[0]
            else:
                loss1 = None

            loss, acc = base_model.module.get_loss_acc(ret, label)
            if loss1 is not None:
                _loss = loss + 3 * loss1
            else:
                _loss = loss
            json_train.update(ret, label, loss=_loss)
            # Average (not sum) gradients over the step_per_update accumulated batches
            (_loss / config.step_per_update).backward()

            if num_iter == config.step_per_update:
                if config.get('grad_norm_clip') is not None:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.grad_norm_clip, norm_type=2)
                num_iter = 0
                optimizer.step()
                base_model.zero_grad()

            if args.distributed:
                loss = dist_utils.reduce_tensor(loss, args)
                acc = dist_utils.reduce_tensor(acc, args)
            losses.update([loss.item(), acc.item()])

            if args.distributed:
                torch.cuda.synchronize()

            batch_pbar.set_postfix({'loss': f'{losses.avg(0):.4f}', 'acc': f'{losses.avg(1):.1f}%'})

        batch_pbar.close()
        
        if num_iter > 0:
            # The last group may contain fewer than the configured microbatches.
            for parameter in base_model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(config.step_per_update / num_iter)
            if config.get('grad_norm_clip') is not None:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.grad_norm_clip, norm_type=2)
            optimizer.step()
            base_model.zero_grad()

        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        lr = optimizer.param_groups[0]['lr']

        # Validation on val set
        if epoch % args.val_freq == 0 and epoch != 0:
            metrics, val_metrics_dict = validate(
                base_model, val_dataloader, epoch, args, config, 
                val_metrics_tracker, logger=None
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

            better = metrics.better_than(best_metrics)
            val_acc = val_metrics_dict['val_acc']
            best_val_acc = val_metrics_tracker.best_acc
            
            status = "🌟 NEW BEST!" if better else ""
            epoch_pbar.set_postfix({'loss': f'{losses.avg(0):.3f}', 'val_acc': f'{val_acc:.1f}%', 'best': f'{best_val_acc:.1f}%'})
            
            log_msg = f"│ Epoch {epoch:3d} │ Loss: {losses.avg(0):.4f} │ Val: {val_acc:.1f}% │ Best: {best_val_acc:.1f}% │ {epoch_time:.1f}s {status}"
            tqdm.write(log_msg)
            
            if better:
                best_metrics = metrics
                best_val_epoch = epoch
                builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-best', args, logger=None)
            
            builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-last', args, logger=None)
        else:
            epoch_pbar.set_postfix({'loss': f'{losses.avg(0):.3f}', 'acc': f'{losses.avg(1):.1f}%'})

        json_history.record_epoch(epoch, json_train.compute(), json_history.last_evaluation.get('val'),
                                  epoch_learning_rates, time.time() - epoch_start_time,
                                  selected_best=(best_val_epoch == epoch and 'val' in json_history.last_evaluation))

    epoch_pbar.close()
    
    # ========== FINAL EVALUATION ON TEST SET ==========
    print_log(f"\n{'═' * 80}", logger=logger)
    print_log("                         FINAL TEST SET EVALUATION", logger=logger)
    print_log(f"{'═' * 80}\n", logger=logger)
    
    best_ckpt_path = os.path.join(args.experiment_path, 'ckpt-best.pth')
    if os.path.exists(best_ckpt_path):
        print_log(f"📂 Loading best model from epoch {best_val_epoch}: {best_ckpt_path}", logger=logger)
        checkpoint = torch.load(best_ckpt_path, map_location='cpu', weights_only=False)
        best_val_epoch = checkpoint.get('epoch', best_val_epoch)
        # Handle module prefix mismatch (DataParallel saves with 'module.' prefix)
        state_dict = checkpoint['base_model']
        # Check if state_dict has 'module.' prefix but we need to load without it
        if list(state_dict.keys())[0].startswith('module.'):
            # Remove 'module.' prefix
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        base_model.module.load_state_dict(state_dict)
    else:
        print_log("⚠️  Best checkpoint not found, using last model", logger=logger)
    
    print_log(f"🔬 Evaluating on test set ({len(test_dataloader.dataset)} samples)...", logger=logger)
    test_results = evaluate_on_test_set(base_model, test_dataloader, args, config, class_names, logger=logger)
    
    json_history.finish(checkpoint=best_ckpt_path if os.path.exists(best_ckpt_path) else 'last_in_memory',
                        checkpoint_epoch=best_val_epoch if os.path.exists(best_ckpt_path) else epoch)

    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return test_results

    # Create test metrics tracker for saving
    test_metrics_tracker = ValidationMetricsTracker(num_classes, class_names=class_names)
    test_metrics_tracker.best_acc = test_results['accuracy']
    test_metrics_tracker.best_acc_epoch = best_val_epoch
    test_metrics_tracker.balanced_acc_at_best_acc = test_results['balanced_acc']
    test_metrics_tracker.f1_macro_at_best_acc = test_results['f1_macro']
    test_metrics_tracker.f1_weighted_at_best_acc = test_results['f1_weighted']
    test_metrics_tracker.precision_macro_at_best_acc = test_results['precision_macro']
    test_metrics_tracker.precision_weighted_at_best_acc = test_results['precision_weighted']
    test_metrics_tracker.recall_macro_at_best_acc = test_results['recall_macro']
    test_metrics_tracker.recall_weighted_at_best_acc = test_results['recall_weighted']
    test_metrics_tracker.kappa_at_best_acc = test_results['kappa']
    test_metrics_tracker.mcc_at_best_acc = test_results['mcc']
    test_metrics_tracker.confusion_matrix_at_best_acc = test_results['confusion_matrix']
    test_metrics_tracker.predictions_at_best_acc = test_results['predictions']
    test_metrics_tracker.labels_at_best_acc = test_results['labels']
    
    for class_name in class_names:
        if class_name in test_results['per_class_report']:
            report = test_results['per_class_report'][class_name]
            test_metrics_tracker.per_class_precision_at_best_acc[f"precision_{class_name}"] = report['precision'] * 100
            test_metrics_tracker.per_class_recall_at_best_acc[f"recall_{class_name}"] = report['recall'] * 100
            test_metrics_tracker.per_class_f1_at_best_acc[f"f1_{class_name}"] = report['f1-score'] * 100
            test_metrics_tracker.per_class_support_at_best_acc[f"support_{class_name}"] = report['support']
    
    test_metrics_dict = {
        'Accuracy': f"{test_results['accuracy']:.2f}%",
        'Balanced': f"{test_results['balanced_acc']:.2f}%",
        'F1 Macro': f"{test_results['f1_macro']:.2f}%",
        'F1 Weight': f"{test_results['f1_weighted']:.2f}%",
        'Precision': f"{test_results['precision_macro']:.2f}%",
        'Recall': f"{test_results['recall_macro']:.2f}%",
        'Kappa': f"{test_results['kappa']:.2f}%",
        'MCC': f"{test_results['mcc']:.2f}%",
    }
    
    table = format_metrics_table(test_metrics_dict, f"Test Results (Best Val @ Epoch {best_val_epoch})")
    print_log(table, logger=logger)
    
    if class_names:
        print_log(f"\n📊 Per-Class Performance (Test Set):", logger=logger)
        print_log(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}", logger=logger)
        print_log(f"{'─' * 55}", logger=logger)
        for class_name in class_names:
            if class_name in test_results['per_class_report']:
                r = test_results['per_class_report'][class_name]
                print_log(f"{class_name:<15} {r['precision']*100:>9.1f}% {r['recall']*100:>9.1f}% {r['f1-score']*100:>9.1f}% {r['support']:>10}", logger=logger)
    
    # Save outputs
    print_log(f"\n📁 Saving outputs to: {args.experiment_path}", logger=logger)
    
    cm_filename = f"confusion_matrix_test_{model_name}.pdf"
    cm_path = os.path.join(args.experiment_path, cm_filename)
    test_metrics_tracker.save_confusion_matrix_pdf(cm_path, title=f"Test Confusion Matrix - {model_name}")
    
    cm_latex_path = cm_path.replace('.pdf', '.tex')
    test_metrics_tracker.save_confusion_matrix_latex(cm_latex_path, title=f"Test Confusion Matrix - {model_name}")
    
    history_filename = f"training_history_{model_name}.pdf"
    history_path = os.path.join(args.experiment_path, history_filename)
    val_metrics_tracker.save_training_history_plot(history_path, title=f"{model_name}")
    
    history_csv_path = os.path.join(args.experiment_path, f"training_history_{model_name}.csv")
    val_metrics_tracker.save_history_csv(history_csv_path)
    
    # Save test results CSV (same format as fold_0_*.csv)
    test_results_filename = f"test_results_{model_name}.csv"
    test_results_path = os.path.join(args.experiment_path, test_results_filename)
    test_metrics_tracker.save_cv_results_csv(
        test_results_path,
        model_name=model_name,
        fold=0,
        k_folds=1,
        trainable_params=trainable_params,
        total_params=total_params,
        extra_info={
            'dataset': dataset_name,
            'max_epoch': config.max_epoch,
            'npoints': config.npoints,
            'batch_size': config.dataset.train.others.bs,
            'learning_rate': config.optimizer.kwargs.lr,
            'best_val_epoch': best_val_epoch,
            'best_val_acc': val_metrics_tracker.best_acc,
        }
    )
    
    # Save cv_summary.csv for compatibility with generate_comparison_table.py
    # Uses TEST SET metrics (not validation) - same format as runner_finetune.py
    import pandas as pd
    best_metrics_dict = test_metrics_tracker.get_best_metrics_dict(trainable_params=trainable_params)
    
    core_metrics = ['best_accuracy', 'balanced_acc', 'f1_macro', 'f1_weighted',
                   'precision_macro', 'precision_weighted', 'recall_macro', 
                   'recall_weighted', 'kappa', 'mcc']
    
    summary_data = {
        'model_name': model_name,
        'dataset': dataset_name,
        'k_folds': 1,  # Single test set evaluation
        'trainable_params_M': trainable_params / 1e6,
        'total_params_M': total_params / 1e6,
        'avg_epoch_time_s': sum(epoch_times) / len(epoch_times) if epoch_times else 0.0,
        'best_val_epoch': best_val_epoch,
        'best_val_acc': val_metrics_tracker.best_acc,
    }
    
    # Add core metrics with _mean, _std, and combined format
    for metric in core_metrics:
        val = best_metrics_dict.get(metric, 0.0)
        summary_data[f'{metric}_mean'] = val
        summary_data[f'{metric}_std'] = 0.0  # No std for single run
        summary_data[metric] = f"{val:.2f} ± 0.00"
    
    # Add per-class metrics if available
    for key, value in best_metrics_dict.items():
        if key.startswith(('precision_', 'recall_', 'f1_')) and key not in core_metrics:
            summary_data[f'{key}_mean'] = value
            summary_data[f'{key}_std'] = 0.0
            summary_data[key] = f"{value:.2f} ± 0.00"
        elif key.startswith('support_'):
            summary_data[key] = int(value)
    
    summary_df = pd.DataFrame([summary_data])
    summary_csv_path = os.path.join(args.experiment_path, 'cv_summary.csv')
    summary_df.to_csv(summary_csv_path, index=False)
    
    print_log(f"   ✓ Confusion matrix: {cm_filename}", logger=logger)
    print_log(f"   ✓ Training history: {history_filename.replace('.pdf', '_*.pdf')}", logger=logger)
    print_log(f"   ✓ Test results: {test_results_filename}", logger=logger)
    print_log(f"   ✓ Summary CSV: cv_summary.csv (TEST SET metrics)", logger=logger)
    
    print_log(f"\n{'═' * 80}", logger=logger)
    print_log(f"✅ Training complete! Best val epoch: {best_val_epoch}", logger=logger)
    print_log(f"   Val accuracy: {val_metrics_tracker.best_acc:.2f}%", logger=logger)
    print_log(f"   Test accuracy: {test_results['accuracy']:.2f}%", logger=logger)
    print_log(f"{'═' * 80}\n", logger=logger)
    
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    
    return {
        'val_metrics_tracker': val_metrics_tracker,
        'test_metrics_tracker': test_metrics_tracker,
        'test_results': test_results,
        'model_type': model_name,
        'dataset_name': dataset_name,
        'trainable_params': trainable_params,
        'total_params': total_params,
        'avg_epoch_time': avg_epoch_time,
        'best_val_epoch': best_val_epoch,
        'best_val_acc': val_metrics_tracker.best_acc,
        'test_acc': test_results['accuracy'],
    }
