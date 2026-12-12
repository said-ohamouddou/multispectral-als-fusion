"""Evaluate released checkpoints on the benchmark test set, one by one and as a majority-vote ensemble.

Each released file (see the top-level README) holds the model weights and the resolved training config of one
run, so no run folder is needed. For every checkpoint, this script
  1. builds that seed's test data if it is missing (as main.py does: preprocessing/preprocess_paper_fixed.py),
  2. computes softmax probabilities for the 5,261 test trees,
  3. reports OA, macro accuracy (macro recall) and macro F1, next to the values stored at training time.
The checkpoints are then combined by majority vote, ties broken by the mean softmax probability (as in the
paper and scripts/vote_pointtransformer.py).

  python scripts/evaluate_checkpoints.py --checkpoints ../checkpoints/<sensor>          # this sensor's folder
  python scripts/evaluate_checkpoints.py --checkpoints ... --output results/release     # also save predictions

Run from the sensor folder (the one containing main.py). GPU inference with the CUDA extensions is not
bit-exact across GPUs and library builds, so a few test trees can change class. The script reports metric
differences; the released files do not contain reference predictions for a per-tree comparison.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from backbonds import build_model_from_cfg  # noqa: E402
from datasets import build_dataset_from_cfg  # noqa: E402
from utils.training_metrics import classification_metrics  # noqa: E402
from vote_pointtransformer import hard_vote, to_device  # noqa: E402

METRICS = [('accuracy', 'OA'), ('balanced_accuracy', 'macro acc.'), ('f1_macro', 'macro F1')]
SEEDS = {2, 4, 8, 16, 32}


def load_checkpoints(folder):
    """Load this sensor's released models once and reject incompatible ensembles."""
    loaded = []
    seen = set()
    class_names = None
    for path in folder.glob('*.pth'):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        required = {'config', 'base_model', 'seed', 'sensor', 'class_names', 'backbone', 'fusion'}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError(f'{path.name}: incomplete released checkpoint')
        seed = checkpoint['seed']
        if checkpoint['sensor'] != ROOT.name:
            raise ValueError(f'{path.name}: expected sensor {ROOT.name}')
        if checkpoint['backbone'] != 'pointtransformer' or checkpoint['fusion'] != 'fastkan':
            raise ValueError(f'{path.name}: expected Point Transformer with FastKAN')
        if seed not in SEEDS or seed in seen:
            raise ValueError(f'{path.name}: unsupported or duplicate seed {seed}')
        names = checkpoint['class_names']
        if len(names) != 9 or len(set(names)) != 9:
            raise ValueError(f'{path.name}: expected nine distinct class names')
        if class_names is not None and names != class_names:
            raise ValueError(f'{path.name}: class order differs between checkpoints')
        class_names = names
        seen.add(seed)
        loaded.append((path, checkpoint))
    if not loaded:
        raise ValueError(f'no .pth files in {folder}')
    return sorted(loaded, key=lambda item: item[1]['seed'])


def prepare_test_data(config, seed):
    """Build the seed's data folder when missing (main.prepare_seed_data); the dataset checks its file hashes."""
    from utils.helials_split import project_path
    base = config.dataset.test._base_
    if (project_path(base.DATA_PATH) / 'metadata.json').exists() and project_path(base.SPLIT_PATH).exists():
        return
    import main
    main.prepare_seed_data(config, seed)


@torch.no_grad()
def probabilities(checkpoint, device, batch_size, num_workers):
    config = EasyDict(checkpoint['config'])
    prepare_test_data(config, checkpoint['seed'])
    test = config.dataset.test
    dataset = build_dataset_from_cfg(test._base_, test.others)
    if list(dataset.classes) != list(checkpoint['class_names']):
        raise ValueError('class order of the data differs from the checkpoint')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == 'cuda')
    model = build_model_from_cfg(config.model)
    model.load_state_dict(checkpoint['base_model'], strict=True)
    model.to(device).eval()
    rows = {}
    for _, sample_ids, data in tqdm(loader, desc=f'seed {checkpoint["seed"]}', leave=False):
        if isinstance(data, dict):
            inputs, labels = to_device(data, device), data['label']
        else:
            inputs, labels = to_device(data[0], device), data[1]
        logits = model(inputs)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for sid, label, p in zip(sample_ids, labels.reshape(-1).tolist(), probs):
            if sid in rows:
                raise ValueError(f'duplicate test tree: {sid}')
            rows[sid] = (int(label), p)
    ids = sorted(rows)
    return np.array(ids), np.array([rows[i][0] for i in ids]), np.stack([rows[i][1] for i in ids])


def line(name, metrics, expected=None):
    cells = []
    for key, label in METRICS:
        cell = f'{label} {100 * metrics[key]:.1f}%'
        if expected and key in expected:
            cell += f' (expected {100 * expected[key]:.1f}%)'
        cells.append(cell)
    return f'{name:<10} ' + ', '.join(cells)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoints', type=Path, required=True, help='folder with the released .pth files')
    p.add_argument('--output', type=Path, help='optional folder for predictions.csv and metrics.json')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()

    if args.batch_size < 1 or args.num_workers < 0:
        p.error('--batch-size must be positive and --num-workers must be nonnegative')
    try:
        checkpoints = load_checkpoints(args.checkpoints)
    except ValueError as exc:
        p.error(str(exc))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    expected_vote = json.loads((ROOT / 'scripts/release_expected.json').read_text())

    ids = labels = class_names = None
    all_probs, per_seed = [], {}
    for f, ckpt in checkpoints:
        sid, lab, prob = probabilities(ckpt, device, args.batch_size, args.num_workers)
        if ids is None:
            ids, labels, class_names = sid, lab, ckpt['class_names']
        elif not (np.array_equal(ids, sid) and np.array_equal(labels, lab)):
            raise ValueError(f'{f.name}: test trees or labels differ between checkpoints')
        metrics = classification_metrics(labels, prob.argmax(1), class_names)
        per_seed[ckpt['seed']] = {k: metrics[k] for k, _ in METRICS}
        all_probs.append(prob)
        print(line(f'seed {ckpt["seed"]}', metrics, ckpt.get('test')))

    probs = np.stack(all_probs)
    vote = hard_vote(probs)
    metrics = classification_metrics(labels, vote, class_names)
    sensor = ckpt['sensor']
    expected = expected_vote.get(sensor) if len(checkpoints) == 5 else None
    print(line('vote', metrics, expected))
    if expected:
        gap = max(abs(metrics[k] - expected[k]) for k, _ in METRICS) * 100
        print(f'largest difference from the paper: {gap:.2f} percentage points')

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        with open(args.output / 'predictions.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['tree_id', 'label', 'vote'] + [f'seed{s}' for s in per_seed])
            for i, tree in enumerate(ids):
                w.writerow([tree, class_names[labels[i]], class_names[vote[i]]]
                           + [class_names[p[i].argmax()] for p in all_probs])
        (args.output / 'metrics.json').write_text(json.dumps(
            dict(sensor=sensor, n_test=int(len(ids)), per_seed=per_seed,
                 vote={k: metrics[k] for k, _ in METRICS}), indent=2) + '\n')
        print(f'saved {args.output}/predictions.csv and metrics.json')


if __name__ == '__main__':
    main()
