"""
Validation Module
Handles validation logic during training
"""

from utils.training_metrics import ClassificationAccumulator, publish_evaluation

import torch
import numpy as np
from utils.logger import print_log
from .metrics_tracker import Acc_Metric


def validate(base_model, test_dataloader, epoch, args, config, 
             metrics_tracker, logger=None):
    """Validate the model and update metrics tracker."""
    
    base_model.eval()  # set model to eval mode
    json_meter = ClassificationAccumulator.for_loader(test_dataloader, config, evaluation=True)
    test_pred = []
    test_label = []
    npoints = config.npoints
    
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            points = data[0].cuda()
            label = data[1].cuda()
            #points = misc.fps(points, npoints)
            logits = base_model(points)
            
            # Handle tuple/list returns
            if isinstance(logits, (tuple, list)) and len(logits) > 1:
                logits = logits[0]
                
            target = label.view(-1)
            json_meter.update(logits, label, sample_ids=model_ids if json_meter.deduplicate else None)
            pred = logits.argmax(-1).view(-1)
            test_pred.append(pred.detach())
            test_label.append(target.detach())
            
        summary = publish_evaluation(args, 'val', json_meter)
        test_pred_np = np.asarray([r['prediction'] for r in json_meter.predictions])
        test_label_np = np.asarray([r['label'] for r in json_meter.predictions])

        acc = summary['accuracy'] * 100.
        balanced_acc = summary['balanced_accuracy'] * 100.
        
        # Calculate current F1 scores
        f1_macro = summary['f1_macro'] * 100.
        f1_weighted = summary['f1_weighted'] * 100.
        
        # Calculate current precision
        precision_macro = summary['precision_macro'] * 100.
        precision_weighted = summary['precision_weighted'] * 100.
        
        # Calculate current recall
        recall_macro = summary['recall_macro'] * 100.
        recall_weighted = summary['recall_weighted'] * 100.
        
        # Calculate current kappa and MCC
        kappa = summary['kappa']
        mcc = summary['mcc']
        
        # Update metrics tracker with current results
        is_best = metrics_tracker.update(
            epoch, 
            acc, 
            balanced_acc, 
            test_pred_np, 
            test_label_np
        )
        
        print_log(
            '[Validation] EPOCH: %d  acc = %.4f%%, balanced_acc = %.4f%%, f1_macro = %.4f%%, kappa = %.4f' % 
            (epoch, acc, balanced_acc, f1_macro, kappa), 
            logger=logger
        )
        
        # Print best metrics summary
        metrics_tracker.print_best_metrics(logger=logger)
        
        if args.distributed:
            torch.cuda.synchronize()
    
    # Return metrics along with current epoch values for history tracking
    return Acc_Metric(acc), {
        'val_acc': acc,
        'val_balanced_acc': balanced_acc,
        'val_f1_macro': f1_macro,
        'val_f1_weighted': f1_weighted,
        'val_precision_macro': precision_macro,
        'val_precision_weighted': precision_weighted,
        'val_recall_macro': recall_macro,
        'val_recall_weighted': recall_weighted,
        'val_kappa': kappa,
        'val_mcc': mcc,
    }
