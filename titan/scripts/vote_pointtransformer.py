"""Five-checkpoint voting ensemble on the held-out test set, per backbone and fusion method.

Methods: the paper-aligned fixed baseline (cfgs/fixed-fusion-paper) and the
three learnable fusions (cfgs/learnable-fusion-paper with --fusion fastkan,
mlp, attention), plain or class-weighted. A method is included when all its
seeds have finished. For each method the best checkpoint of every seed is
rebuilt from the config stored in its run_metadata.json and evaluated on the
same test IDs. Predictions are combined two ways:
  soft: argmax of the mean softmax probability over checkpoints
  hard: majority vote of per-checkpoint argmax; ties go to the tied class with
        the highest mean probability
Metrics use utils.training_metrics.classification_metrics, as in training.
Per-checkpoint probabilities are cached, so re-running only recomputes votes.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from easydict import EasyDict
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import build_dataset_from_cfg  # noqa: E402
from backbonds import build_model_from_cfg  # noqa: E402
from utils.training_metrics import atomic_json, classification_metrics  # noqa: E402

METHODS = {'fixed': 'Fixed', 'fastkan': 'FastKAN', 'mlp': 'MLP', 'attention': 'Attention', 'none': 'No fusion'}
TABLE = [('accuracy', 'OA (%)', 100), ('balanced_accuracy', 'BA (%)', 100),
         ('precision_macro', 'Macro P (%)', 100), ('f1_macro', 'Macro F1 (%)', 100),
         ('f1_weighted', 'Weighted F1 (%)', 100), ('kappa', 'Kappa', 1), ('mcc', 'MCC', 1)]


# Optech Titan main experiment (2048 points).
BACKBONES = {'pointtransformer': 'PointTransformer', 'pointnet': 'PointNet', 'pointnet2': 'PointNet++',
             'pointtransformerv2': 'PointTransformerV2',
             'pointtransformer_frozen': 'PointTransformer, FastKAN fusion frozen (backbone only)',
             # ablation controls (scripts/run_ablation_controls.sh)
             'pointtransformer_nofusion': 'PointTransformer, per-channel input (no fusion)',
             'pointtransformer_eqcount': 'PointTransformer, FastKAN, equal real-return counts per channel',
             'pointtransformer_srcflag': 'PointTransformer, fixed input + source-channel flag',
             'pointtransformer_nocontext': 'PointTransformer, FastKAN without cross-channel context',
             'pointtransformer_padcopy': 'PointTransformer, FastKAN, padded rows copy their original\'s features'}


def run_directory(method, variant, seed, prefix='paper_seed', backbone='pointtransformer'):
    """Experiment folder written by scripts/train_*paper*.sh for one backbone, method and seed."""
    config = backbone if variant == 'plain' else f'{backbone}_weighted'
    if method == 'fixed':
        return ROOT / 'experiments/fixed-fusion-paper' / config / f'{prefix}{seed}'
    return ROOT / 'experiments/learnable-fusion-paper' / config / method / f'{prefix}{seed}'


def to_device(value, device):
    if isinstance(value, dict):
        return {k: v.to(device, non_blocking=True) for k, v in value.items() if k != 'label'}
    return value.to(device, non_blocking=True)


@torch.no_grad()
def checkpoint_probabilities(run_dir, device, batch_size, num_workers):
    """Softmax probabilities of ckpt-best.pth for every test sample, ordered by ID."""
    metadata = json.loads((run_dir / 'run_metadata.json').read_text())
    config = EasyDict(metadata['config'])
    test_cfg = config.dataset.test
    dataset = build_dataset_from_cfg(test_cfg._base_, test_cfg.others)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda')

    model = build_model_from_cfg(config.model)
    checkpoint = torch.load(run_dir / 'ckpt-best.pth', map_location='cpu', weights_only=False)
    state = {k.removeprefix('module.'): v for k, v in checkpoint['base_model'].items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    rows = {}
    for _, sample_ids, data in tqdm(loader, desc=run_dir.name, leave=False):
        if isinstance(data, dict):
            inputs, labels = to_device(data, device), data['label']
        else:
            inputs, labels = to_device(data[0], device), data[1]
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for sid, label, p in zip(sample_ids, labels.reshape(-1).tolist(), probs):
            if sid in rows and rows[sid][0] != label:
                raise ValueError(f'Conflicting labels for test sample {sid}')
            rows.setdefault(sid, (int(label), p))
    ids = sorted(rows)
    return dict(sample_ids=np.array(ids), labels=np.array([rows[i][0] for i in ids]),
                probs=np.stack([rows[i][1] for i in ids]), epoch=int(checkpoint.get('epoch', -1)),
                class_names=list(dataset.classes))


def file_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def inference_fingerprint(run_dir):
    """Validate completion, implementation and current inputs before using probabilities."""
    import hashlib
    from utils.experiment_provenance import certify_source
    metadata = json.loads((run_dir / 'run_metadata.json').read_text())
    final = json.loads((run_dir / 'final_metrics.json').read_text())
    if final.get('status') != 'completed':
        raise ValueError(f'{run_dir}: training is incomplete')
    problems = certify_source(metadata.get('source_sha256'))
    if problems:
        raise ValueError(f'{run_dir}: implementation differs from the run (undocumented changes): ' + '; '.join(problems))
    cfg = EasyDict(metadata['config'])
    # Construction validates the split and the actual test-file content fingerprints.
    dataset = build_dataset_from_cfg(cfg.dataset.test._base_, cfg.dataset.test.others)
    from utils.local_fusion_data import manifest_hash
    if metadata.get('split', {}).get('manifest_sha256') != manifest_hash(dataset.manifest):
        raise ValueError('Run and current evaluation manifest differ')
    from utils.helials_split import project_path
    files = [run_dir / 'run_metadata.json', run_dir / 'test_predictions.json',
             project_path(cfg.dataset.test._base_.SPLIT_PATH),
             project_path(cfg.dataset.test._base_.DATA_PATH) / 'metadata.json']
    if metadata.get('dataset_metadata_sha256') != file_sha256(files[-1]):
        raise ValueError('Run and current dataset build differ')
    if final.get('checkpoint_sha256') != file_sha256(run_dir / 'ckpt-best.pth'):
        raise ValueError('Checkpoint differs from the completed run or has no completion fingerprint')
    files.append(run_dir / 'final_metrics.json')
    statistics = cfg.model.get('fusion', {}).get('statistics_path')
    if statistics:
        files.append(project_path(statistics))
    payload = dict(checkpoint=file_sha256(run_dir / 'ckpt-best.pth'),
                   files={str(p): file_sha256(p) for p in files},
                   ids=dataset.segment_ids, classes=dataset.classes)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def save_cache(cache, result):
    np.savez_compressed(cache, sample_ids=result['sample_ids'], labels=result['labels'],
                        probs=result['probs'], epoch=result['epoch'],
                        class_names=np.array(result['class_names']), ckpt_sha256=np.array(result['ckpt_sha256']),
                        inference_sha256=np.array(result['inference_sha256']))


def read_verified_cache(run_dir, cache, signature=None):
    signature = signature or inference_fingerprint(run_dir)
    with np.load(cache, allow_pickle=False) as z:
        data = dict(z)
    if str(data.get('inference_sha256', '')) != signature:
        raise ValueError(f'{cache}: stale or unverified inference provenance; recompute voting')
    result = dict(sample_ids=data['sample_ids'], labels=data['labels'], probs=data['probs'],
                  epoch=int(data['epoch']), class_names=[str(c) for c in data['class_names']],
                  ckpt_sha256=str(data['ckpt_sha256']), inference_sha256=signature)
    probs = result['probs']
    if (probs.shape != (len(result['labels']), len(result['class_names']))
            or not np.isfinite(probs).all() or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-5)):
        raise ValueError(f'{cache}: invalid probability matrix')
    if check_against_training(run_dir, result) != 1.0:
        raise ValueError(f'{cache}: predictions differ from the completed run')
    return result


def load_or_compute(run_dir, cache, device, args):
    signature = inference_fingerprint(run_dir)
    if cache.exists() and not args.recompute:
        try:
            return read_verified_cache(run_dir, cache, signature)
        except ValueError as exc:
            print(f'{exc}; recomputing')
    result = checkpoint_probabilities(run_dir, device, args.batch_size, args.num_workers)
    result['ckpt_sha256'] = file_sha256(run_dir / 'ckpt-best.pth')
    result['inference_sha256'] = signature
    if check_against_training(run_dir, result) != 1.0:
        raise ValueError(f'{run_dir}: inference differs from saved predictions; investigate before exporting')
    save_cache(cache, result)
    return result


def check_against_training(run_dir, result):
    """Agreement with the predictions saved when the run finished."""
    document = json.loads((run_dir / 'test_predictions.json').read_text())
    if document['class_names'] != result['class_names']:
        raise ValueError('Prediction class order changed')
    rows = document['samples']
    truth = {r['sample_id']: r['label'] for r in rows}
    if len(truth) != len(rows) or len(set(result['sample_ids'])) != len(result['sample_ids']):
        raise ValueError('Duplicate prediction IDs')
    if truth != dict(zip(result['sample_ids'].tolist(), result['labels'].tolist())):
        raise ValueError('Prediction labels or IDs changed')
    saved = {s['sample_id']: s['prediction'] for s in rows}
    ours = dict(zip(result['sample_ids'].tolist(), result['probs'].argmax(1).tolist()))
    if set(saved) != set(ours):
        raise ValueError(f'{run_dir}: test IDs differ from the saved training predictions')
    return sum(saved[k] == ours[k] for k in ours) / len(ours)


def hard_vote(probs):
    """probs: (checkpoints, samples, classes). Majority of argmax, ties by mean probability."""
    n_classes = probs.shape[-1]
    votes = np.eye(n_classes, dtype=np.int64)[probs.argmax(-1)].sum(0)  # (samples, classes)
    tied = votes == votes.max(1, keepdims=True)
    return np.where(tied, probs.mean(0), -np.inf).argmax(1)


def summarize(values):
    values = [v for v in values if v is not None]
    return dict(mean=statistics.mean(values), std=statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--backbone', choices=list(BACKBONES), default='pointtransformer')
    p.add_argument('--variant', choices=['plain', 'weighted'], default='plain')
    p.add_argument('--methods', nargs='+', choices=list(METHODS), default=list(METHODS))
    p.add_argument('--seeds', type=int, nargs='+', default=[2, 4, 8, 16, 32])
    p.add_argument('--exp-prefix', default='paper_seed', help='experiment name before the seed')
    p.add_argument('--output', type=Path, help='Default: results/paper_<variant>/<backbone>/voting')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--recompute', action='store_true', help='Ignore cached per-checkpoint probabilities')
    args = p.parse_args()

    output = (args.output or ROOT / f'results/paper_{args.variant}/{args.backbone}/voting').resolve()
    cache_dir = output / 'probabilities'
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    report = dict(schema_version=2, variant=args.variant, backbone=BACKBONES[args.backbone], seeds=args.seeds,
                  checkpoint='ckpt-best.pth (highest validation accuracy)',
                  voting={'soft': 'argmax of mean softmax probability',
                          'hard': 'majority of argmax; ties broken by mean probability'},
                  generated_at=datetime.now(timezone.utc).isoformat(), methods={}, skipped={})
    reference_ids = None
    for method in args.methods:
        label = METHODS[method]
        dirs = {seed: run_directory(method, args.variant, seed, args.exp_prefix, args.backbone) for seed in args.seeds}
        missing = [str(d.relative_to(ROOT)) for d in dirs.values() if not (d / 'ckpt-best.pth').exists()]
        if missing:
            report['skipped'][method] = missing
            print(f'{label}: skipped, unfinished runs: {", ".join(missing)}')
            continue
        runs = []
        for seed, run_dir in dirs.items():
            result = load_or_compute(run_dir, cache_dir / f'{method}_{args.variant}_seed{seed}.npz', device, args)
            result['seed'] = seed
            result['agreement'] = check_against_training(run_dir, result)
            if result['agreement'] < 1.0:  # a few near-ties may flip from GPU rounding; more means a mismatch
                p.exit(1, f'{run_dir}: recomputed predictions differ from the saved test predictions '
                          f'({100 * result["agreement"]:.2f}% agreement); the checkpoint or data changed\n')
            if result['agreement'] < 1.0:
                print(f'WARNING {run_dir}: {100 * result["agreement"]:.3f}% agreement with saved predictions (rounding near-ties)')
            runs.append(result)
            print(f'{label:9s} seed {seed:>3}: epoch {result["epoch"]:>3}, '
                  f'agreement with saved predictions {result["agreement"]*100:.2f}%')
        ids, labels, class_names = runs[0]['sample_ids'], runs[0]['labels'], runs[0]['class_names']
        for run in runs[1:]:
            if not (np.array_equal(run['sample_ids'], ids) and np.array_equal(run['labels'], labels)):
                p.exit(1, f'{label}: checkpoints were evaluated on different test samples\n')
        if reference_ids is None:
            reference_ids = ids
        elif not np.array_equal(reference_ids, ids):
            p.exit(1, f'{label}: test set differs from the other methods\n')

        probs = np.stack([r['probs'] for r in runs])
        single = [classification_metrics(labels, r['probs'].argmax(1), class_names) for r in runs]
        soft_pred, hard_pred = probs.mean(0).argmax(1), hard_vote(probs)
        report['methods'][method] = dict(
            label=label, n_test=int(len(ids)),
            checkpoints=[dict(seed=r['seed'], epoch=r['epoch'], agreement_with_saved=r['agreement'],
                              ckpt_sha256=r['ckpt_sha256'],
                              run=str(dirs[r['seed']].relative_to(ROOT))) for r in runs],
            single_model={m: summarize([s[m] for s in single]) for m, _, _ in TABLE},
            soft_vote=classification_metrics(labels, soft_pred, class_names),
            hard_vote=classification_metrics(labels, hard_pred, class_names))
        with open(output / f'predictions_{method}.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['sample_id', 'label', 'soft_vote', 'hard_vote']
                            + [f'seed{r["seed"]}' for r in runs] + [f'p_{c}' for c in class_names])
            for i, sid in enumerate(ids):
                writer.writerow([sid, labels[i], soft_pred[i], hard_pred[i]]
                                + [int(r['probs'][i].argmax()) for r in runs]
                                + [f'{v:.6f}' for v in probs[:, i].mean(0)])

    if not report['methods']:
        p.exit(1, 'No method has all seeds finished yet\n')
    atomic_json(output / 'voting_results.json', report)
    rows = []
    for data in report['methods'].values():
        rows.append([data['label'], 'Single (mean ± sd)'] + [
            f"{data['single_model'][m]['mean']*s:.{2 if s == 100 else 3}f} ± {data['single_model'][m]['std']*s:.{2 if s == 100 else 3}f}"
            for m, _, s in TABLE])
        for kind in ('soft_vote', 'hard_vote'):
            rows.append([data['label'], f'{kind.split("_")[0].capitalize()} vote ({len(args.seeds)} ckpts)'] + [
                f"{data[kind][m]*s:.{2 if s == 100 else 3}f}" for m, _, s in TABLE])
    with open(output / 'voting_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Fusion', 'Evaluation'] + [t for _, t, _ in TABLE])
        writer.writerows(rows)

    widths = [max(len(str(r[i])) for r in rows + [['Fusion', 'Evaluation'] + [t for _, t, _ in TABLE]])
              for i in range(len(rows[0]))]
    header = ['Fusion', 'Evaluation'] + [t for _, t, _ in TABLE]
    print('\n' + '  '.join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print('  '.join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f'\nResults: {output / "voting_results.json"}\nSummary: {output / "voting_summary.csv"}')


if __name__ == '__main__':
    main()
