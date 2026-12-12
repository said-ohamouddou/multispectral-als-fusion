"""Consistent, atomic JSON exports for every training runner.

Scores are fractions (0..1), kappa/MCC are coefficients (-1..1), losses are
unscaled, times are seconds. Epoch files never contain NaN/Infinity tokens.
"""
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F


def json_value(value):
    if isinstance(value, torch.Tensor):
        return json_value(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, '__dict__'):
        return json_value({k: v for k, v in vars(value).items() if not k.startswith('_')})
    return str(value)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(json_value(value), handle, indent=2, allow_nan=False)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def classification_metrics(labels, predictions, class_names):
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.int64).reshape(-1)
    n = len(class_names)
    if len(labels) != len(predictions) or not len(labels):
        raise ValueError('Metrics require nonempty matching label and prediction arrays')
    if np.any(labels < 0) or np.any(labels >= n) or np.any(predictions < 0) or np.any(predictions >= n):
        raise ValueError('Class IDs outside configured class range')
    cm = np.bincount(labels * n + predictions, minlength=n*n).reshape(n, n)
    support, predicted = cm.sum(1), cm.sum(0)
    tp = cm.diagonal()
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision, recall = divide(tp, predicted), divide(tp, support)
    f1 = divide(2 * precision * recall, precision + recall)
    count = len(labels)
    accuracy = float(tp.sum() / count)
    chance = float(np.dot(support.astype(float), predicted.astype(float)) / count**2)
    denom = float((count**2 - np.dot(predicted.astype(float), predicted)) *
                  (count**2 - np.dot(support.astype(float), support)))
    result = dict(n_samples=count, accuracy=accuracy,
                  balanced_accuracy=float(recall[support > 0].mean()),
                  kappa=(accuracy - chance) / (1 - chance) if chance < 1 else None,
                  mcc=float((tp.sum() * count - np.dot(support, predicted)) / math.sqrt(denom)) if denom > 0 else 0.0,
                  confusion_matrix=cm.tolist())
    for name, values in (('precision', precision), ('recall', recall), ('f1', f1)):
        result[name + '_macro'] = float(values.mean())
        result[name + '_weighted'] = float(np.dot(values, support) / count)
        result[name + '_micro'] = accuracy
    result['per_class'] = [dict(class_id=i, class_name=name, precision=float(precision[i]),
                                recall=float(recall[i]), f1=float(f1[i]), support=int(support[i]))
                           for i, name in enumerate(class_names)]
    return result


class ClassificationAccumulator:
    """Accumulate original logits before backward; globally aggregate for DDP.

    Evaluation IDs deduplicate DistributedSampler padding when available.
    Training has no deduplication: scores describe actually observed batches.
    """
    def __init__(self, class_names, deduplicate=False):
        self.class_names = list(class_names)
        self.deduplicate = deduplicate
        self.rows = []
        self.loss_sum = 0.0
        self.loss_count = 0
        self.has_objective = False
        self.predictions = None

    @classmethod
    def for_loader(cls, loader, config, evaluation=False):
        names = getattr(loader.dataset, 'classes', None)
        if not names:
            names = [f'class_{i}' for i in range(getattr(config.model, 'num_classes', 9))]
        return cls(names, evaluation and hasattr(loader.dataset, 'segment_ids'))

    def update(self, logits, labels, loss=None, sample_ids=None):
        logits = logits.detach()
        labels = labels.detach().reshape(-1).long()
        ce = F.cross_entropy(logits, labels, reduction='none').cpu().tolist()
        pred = logits.argmax(-1).cpu().tolist()
        truth = labels.cpu().tolist()
        ids = list(sample_ids) if sample_ids is not None else [None] * len(truth)
        if len(ids) != len(truth):
            raise ValueError('Sample IDs must match batch size')
        self.rows.extend(zip(ids, truth, pred, ce))
        if loss is not None:
            self.has_objective = True
            self.loss_sum += float(loss.detach().mean().cpu()) * len(truth)
            self.loss_count += len(truth)

    def compute(self):
        packs = [(self.rows, self.loss_sum, self.loss_count, self.has_objective)]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            packs = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(packs, (self.rows, self.loss_sum, self.loss_count, self.has_objective))
        rows = [r for pack in packs for r in pack[0]]
        if self.deduplicate:
            if any(r[0] is None for r in rows):
                raise ValueError('Evaluation deduplication requires segment IDs')
            unique = {}
            for row in rows:
                if row[0] in unique and row[1] != unique[row[0]][1]:
                    raise ValueError('Conflicting labels for an evaluation sample ID')
                unique.setdefault(row[0], row)
            rows = list(unique.values())
        result = classification_metrics([r[1] for r in rows], [r[2] for r in rows], self.class_names)
        result['cross_entropy'] = float(np.mean([r[3] for r in rows]))
        objective_count = sum(p[2] for p in packs)
        result['loss'] = sum(p[1] for p in packs) / objective_count if objective_count else result['cross_entropy']
        result['loss_type'] = 'training_objective' if any(p[3] for p in packs) else 'cross_entropy'
        self.predictions = [dict(sample_id=r[0], label=r[1], prediction=r[2]) for r in rows]
        return result


class TrainingMetrics:
    FILES = ('run_metadata.json', 'metrics_history.json', 'final_metrics.json', 'test_predictions.json')

    def __init__(self, directory, metadata, enabled=True, resume=False, start_epoch=0):
        self.directory = Path(directory)
        self.enabled = enabled
        self.metadata = json_value(metadata)
        self.history = []
        self.last_evaluation = {}
        self.test_predictions = None
        self.started = time.monotonic()
        self.best = None
        if not enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        history_path = self.directory / 'metrics_history.json'
        if resume and history_path.exists():
            old = json.loads((self.directory / 'run_metadata.json').read_text())
            for key in ('model', 'backbone', 'split', 'class_names'):
                if old.get(key) != self.metadata.get(key):
                    raise ValueError(f'Resumed metrics have different {key}')
            self.history = [r for r in json.loads(history_path.read_text())['epochs'] if r['epoch'] < start_epoch]
            self.best = next((r for r in reversed(self.history) if r['selected_best']), None)
        elif not resume and any((self.directory / name).exists() for name in self.FILES):
            archive = self.directory / 'metrics_archive' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive.mkdir(parents=True)
            for name in self.FILES:
                path = self.directory / name
                if path.exists():
                    path.rename(archive / name)
        self.metadata.update(schema_version=1, updated_at=datetime.now(timezone.utc).isoformat(),
                             units={'scores': 'fraction_0_to_1', 'kappa_mcc': 'coefficient_minus1_to_1',
                                    'loss': 'unscaled', 'time': 'seconds'},
                             macro_policy='all configured classes; absent classes score zero',
                             balanced_accuracy_policy='mean recall over represented true classes')
        atomic_json(self.directory / 'run_metadata.json', self.metadata)
        # Clear previous completion on resume; each completed epoch remains durable.
        atomic_json(self.directory / 'final_metrics.json', {'status': 'running', 'schema_version': 1})
        self._save_history()

    def _save_history(self):
        if self.enabled:
            atomic_json(self.directory / 'metrics_history.json', {'schema_version': 1, 'epochs': self.history})

    def record_epoch(self, epoch, train, validation, learning_rates, seconds, selected_best=False):
        if not self.enabled:
            return
        row = json_value(dict(epoch=int(epoch), train=train, validation=validation,
                              learning_rates=learning_rates, duration_seconds=seconds,
                              selected_best=bool(selected_best)))
        self.history = [r for r in self.history if r['epoch'] != epoch] + [row]
        self.history.sort(key=lambda r: r['epoch'])
        if selected_best:
            self.best = row
        self._save_history()

    def finish(self, checkpoint=None, checkpoint_epoch=None, test=None, notes=None):
        if not self.enabled:
            return
        test = test if test is not None else self.last_evaluation.get('test')
        best = self.best
        # Resolve selection by the actual loaded checkpoint, including resume.
        if checkpoint_epoch is not None:
            best = next((r for r in self.history if r['epoch'] == checkpoint_epoch), None)
        table = dict(model=self.metadata.get('model'), backbone=self.metadata.get('backbone'),
                     seed=self.metadata.get('seed'), checkpoint_epoch=checkpoint_epoch)
        if test:
            table.update({k: v for k, v in test.items() if isinstance(v, (int, float)) or v is None})
        from utils.experiment_provenance import file_sha256
        checkpoint_hash = file_sha256(checkpoint) if checkpoint and Path(checkpoint).is_file() else None
        atomic_json(self.directory / 'final_metrics.json', dict(
            schema_version=1, status='completed', units=self.metadata['units'],
            checkpoint=checkpoint, checkpoint_epoch=checkpoint_epoch, checkpoint_sha256=checkpoint_hash,
            best_validation=best['validation'] if best else None,
            last_epoch=self.history[-1] if self.history else None,
            test=test, table_row=table, notes=notes,
            session_seconds=time.monotonic() - self.started))
        if self.test_predictions is not None:
            atomic_json(self.directory / 'test_predictions.json', dict(
                class_names=self.metadata.get('class_names'), samples=self.test_predictions))


def start_metrics(args, config, model, loader, start_epoch=0):
    dataset = loader.dataset
    manifest = getattr(dataset, 'manifest', None)
    split = None
    if manifest:
        split = {key: manifest[key] for key in ('policy', 'seed', 'val_fraction', 'counts', 'source_sha256')}
        split['manifest_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    from utils.experiment_provenance import source_fingerprints
    cfg = json_value(config)
    model_cfg = cfg['model']
    metadata = dict(model=model_cfg['NAME'], backbone=model_cfg.get('backbone', {}).get('NAME'),
                    seed=getattr(args, 'seed', None), class_names=getattr(dataset, 'classes', None),
                    config=cfg, split=split, parameters_total=sum(p.numel() for p in model.parameters()),
                    parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    torch_version=torch.__version__, source_sha256=source_fingerprints())
    from utils.helials_split import project_path
    from utils.experiment_provenance import file_sha256
    base = cfg.get('dataset', {}).get('train', {}).get('_base_', {})
    if base.get('DATA_PATH'):
        data_meta = project_path(base['DATA_PATH']) / 'metadata.json'
        if data_meta.is_file():
            metadata['dataset_metadata_sha256'] = file_sha256(data_meta)
    fusion_cfg = model_cfg.get('fusion', {})
    metadata['fusion_type'] = fusion_cfg.get('type') if model_cfg['NAME'] == 'BackboneWithFusion' else 'static'
    metadata['fusion_mode'] = fusion_cfg.get('mode', 'learnable') if model_cfg['NAME'] == 'BackboneWithFusion' else 'fixed'
    actual_model = model.module if hasattr(model, 'module') else model
    actual_fusion = getattr(actual_model, 'fusion', None)
    metadata['fusion_parameters_total'] = sum(p.numel() for p in actual_fusion.parameters()) if actual_fusion is not None else 0
    metadata['fusion_parameters_trainable'] = sum(p.numel() for p in actual_fusion.parameters() if p.requires_grad) if actual_fusion is not None else 0
    if hasattr(actual_fusion, 'statistics_manifest_sha256'):
        if not split or actual_fusion.statistics_manifest_sha256 != split['manifest_sha256']:
            raise ValueError('Fusion normalization and training data use different splits')
        metadata['normalization_split_sha256'] = actual_fusion.statistics_manifest_sha256
        metadata['normalization'] = {'mean': actual_fusion.feature_mean.detach().cpu().tolist(),
                                     'std': actual_fusion.feature_std.detach().cpu().tolist()}
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else getattr(args, 'local_rank', 0)
    recorder = TrainingMetrics(args.experiment_path, metadata, enabled=rank == 0,
                               resume=getattr(args, 'resume', False), start_epoch=start_epoch)
    args._json_metrics = recorder
    return recorder


def publish_evaluation(args, phase, meter):
    summary = meter.compute()  # All ranks participate even though only rank zero writes.
    recorder = getattr(args, '_json_metrics', None)
    if recorder is not None:
        recorder.last_evaluation[phase] = summary
        if phase == 'test':
            recorder.test_predictions = meter.predictions
    return summary
