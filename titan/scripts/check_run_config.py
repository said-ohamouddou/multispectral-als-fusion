"""Does a completed run match the current configuration?

Compares the resolved config saved in <run>/run_metadata.json with the current YAML
(seed placeholders resolved, --fusion applied) on the settings that define the
experiment: model, data/split, optimizer, schedule, batch and augmentation.
Used by the launchers before skipping a completed run.

  python scripts/check_run_config.py RUN_DIR CONFIG SEED [--fusion F]
Exit status: 0 = match, 1 = mismatch (differences printed), 2 = no saved metadata.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.config import cfg_from_yaml_file, resolve_seed_placeholders  # noqa: E402

TOP_KEYS = ('model', 'optimizer', 'scheduler', 'max_epoch', 'total_bs', 'step_per_update', 'npoints',
            'grad_norm_clip', 'augmentation', 'augmentation_params', 'val_freq')
DATA_KEYS = ('NAME', 'DATA_PATH', 'SPLIT_PATH', 'NORMALIZATION_PATH', 'N_POINTS', 'POINTS_PER_SENSOR',
             'val_ratio', 'seed', 'PREPROCESSING')


def plain(value):
    return json.loads(json.dumps(value, default=str))


def relevant(config):
    out = {k: config.get(k) for k in TOP_KEYS}
    out['dataset'] = {}
    for phase, entry in sorted((config.get('dataset') or {}).items()):
        # The runner copies the phase's runtime fields (subset, bs) into _base_ before saving
        # the config; they are not dataset settings (subset is compared via `others`, and the
        # batch size via total_bs), so they are excluded from the comparison.
        base = {k: v for k, v in (entry.get('_base_') or {}).items() if k not in ('subset', 'bs')}
        out['dataset'][phase] = dict(base=base,
            others={k: v for k, v in (entry.get('others') or {}).items() if k != 'bs'})
    return plain(out)


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            yield from differences(a.get(key), b.get(key), f'{path}.{key}' if path else key)
    elif a != b:
        yield f'{path}: saved {a!r} vs current {b!r}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir', type=Path)
    p.add_argument('config', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--fusion', default=None)
    args = p.parse_args()
    meta_path = args.run_dir / 'run_metadata.json'
    if not meta_path.exists():
        print(f'{args.run_dir}: no run_metadata.json')
        sys.exit(2)
    metadata = json.loads(meta_path.read_text())
    from utils.experiment_provenance import certify_source
    problems = certify_source(metadata.get('source_sha256'))
    if problems:
        print(f'{args.run_dir}: implementation differs from the run (undocumented changes); cannot reuse as a current run')
        for problem in problems:
            print('  ' + problem)
        sys.exit(1)
    from utils.experiment_provenance import file_sha256
    from utils.helials_split import project_path
    required = ('final_metrics.json', 'metrics_history.json', 'test_predictions.json', 'ckpt-best.pth')
    if any(not (args.run_dir / name).is_file() for name in required):
        print('Incomplete completed-run artifacts'); sys.exit(1)
    final = json.loads((args.run_dir / 'final_metrics.json').read_text())
    history = json.loads((args.run_dir / 'metrics_history.json').read_text())['epochs']
    expected_epochs = int(metadata['config']['max_epoch'])
    data_meta = project_path(metadata['config']['dataset']['train']['_base_']['DATA_PATH']) / 'metadata.json'
    if (final.get('status') != 'completed'
            or final.get('checkpoint_sha256') != file_sha256(args.run_dir / 'ckpt-best.pth')
            or [r['epoch'] for r in history] != list(range(1, expected_epochs + 1))
            or metadata.get('dataset_metadata_sha256') != file_sha256(data_meta)):
        print('Run completion, checkpoint, epoch history, or dataset provenance differs'); sys.exit(1)
    saved = relevant(metadata['config'])
    current = resolve_seed_placeholders(cfg_from_yaml_file(str(args.config)), args.seed)
    if args.fusion:
        current.model.fusion.type = args.fusion
    current = relevant(current)
    diff = list(differences(saved, current))
    if diff:
        print(f'{args.run_dir} was trained with a different configuration than {args.config}:')
        for line in diff:
            print('  ' + line)
        sys.exit(1)


if __name__ == '__main__':
    main()
