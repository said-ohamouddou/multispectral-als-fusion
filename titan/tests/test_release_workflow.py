"""Release evaluation and launcher regression checks without data or GPU inference."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def evaluator():
    spec = importlib.util.spec_from_file_location('release_evaluation', ROOT / 'scripts/evaluate_checkpoints.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint(seed=2, **updates):
    value = dict(config={}, base_model={'weight': torch.ones(1)}, seed=seed, sensor=ROOT.name,
                 class_names=[f'class{i}' for i in range(9)], backbone='pointtransformer', fusion='fastkan')
    value.update(updates)
    return value


def test_release_checkpoints_sorted_by_seed(tmp_path):
    torch.save(checkpoint(4), tmp_path / 'a.pth')
    torch.save(checkpoint(2), tmp_path / 'b.pth')
    assert [c['seed'] for _, c in evaluator().load_checkpoints(tmp_path)] == [2, 4]


@pytest.mark.parametrize('updates,match', [
    ({'sensor': 'wrong'}, 'expected sensor'),
    ({'backbone': 'pointnet'}, 'expected Point Transformer'),
    ({'seed': 999}, 'unsupported or duplicate seed'),
    ({'class_names': ['same'] * 9}, 'nine distinct'),
])
def test_invalid_release_metadata_rejected(tmp_path, updates, match):
    torch.save(checkpoint(**updates), tmp_path / 'model.pth')
    with pytest.raises(ValueError, match=match):
        evaluator().load_checkpoints(tmp_path)


def test_duplicate_release_seeds_rejected(tmp_path):
    for name in ['a.pth', 'b.pth']:
        torch.save(checkpoint(), tmp_path / name)
    with pytest.raises(ValueError, match='duplicate seed'):
        evaluator().load_checkpoints(tmp_path)


def test_release_prediction_export(tmp_path, monkeypatch):
    module = evaluator()
    torch.save(checkpoint(4), tmp_path / 'a.pth')
    torch.save(checkpoint(2), tmp_path / 'b.pth')
    output = tmp_path / 'output'
    probs = np.eye(9)[[0, 1]]
    monkeypatch.setattr(module, 'probabilities', lambda *args: (np.array(['a', 'b']), np.array([0, 1]), probs))
    monkeypatch.setattr(sys, 'argv', ['evaluate_checkpoints.py', '--checkpoints', str(tmp_path), '--output', str(output)])
    module.main()
    metrics = json.loads((output / 'metrics.json').read_text())
    assert metrics['n_test'] == 2 and metrics['vote']['accuracy'] == 1.0
    assert (output / 'predictions.csv').read_text().splitlines() == [
        'tree_id,label,vote,seed2,seed4', 'a,class0,class0,class0,class0', 'b,class1,class1,class1,class1']


@pytest.mark.parametrize('control', ['eqcount', 'srcflag'])
def test_ablation_launcher_propagates_failure(tmp_path, control):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    for name in ['lib_paper_runs.sh', 'run_ablation_controls.sh']:
        shutil.copy2(ROOT / 'scripts' / name, scripts / name)
    stub = tmp_path / 'python-stub'
    stub.write_text('#!/usr/bin/env bash\nexit 7\n')
    stub.chmod(0o755)
    import os
    result = subprocess.run(['bash', str(scripts / 'run_ablation_controls.sh'), control, '2'],
                            env=dict(os.environ, PYTHON_BIN=str(stub)), capture_output=True, text=True)
    assert result.returncode == 7, result.stdout + result.stderr


def test_dataset_registry_accepts_aliases():
    from utils.registry import Registry
    registry = Registry('release-test')

    @registry.register_module(name=['first', 'second'])
    class Example:
        pass

    assert registry.get('first') is Example and registry.get('second') is Example
