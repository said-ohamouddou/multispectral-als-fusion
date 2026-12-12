"""scripts/verify_data.py: folder digests compare point files by bytes and JSON statistics by content."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verifier():
    spec = importlib.util.spec_from_file_location('verify_data', ROOT / 'scripts/verify_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(folder, stats_text, value=1.0):
    folder.mkdir(parents=True)
    np.savez(folder / 'A_1.npz', xyz=np.full((4, 3), value, dtype=np.float32))
    (folder / 'fusion_stats.json').write_text(stats_text)
    (folder / 'metadata.json').write_text('{"created": "%s"}' % stats_text)  # never hashed
    return folder


def test_digest_ignores_json_formatting_and_metadata(tmp_path):
    v = verifier()
    a = build(tmp_path / 'a', '{"mean": [1.0, 2.0]}')
    b = build(tmp_path / 'b', '{\n  "mean": [1.0, 2.0]\n}\n')
    assert v.folder_digest(a) == v.folder_digest(b)
    assert v.folder_digest(a)['files'] == 2


def test_digest_detects_changed_points_and_statistics(tmp_path):
    v = verifier()
    ref = v.folder_digest(build(tmp_path / 'ref', '{"mean": [1.0]}'))
    assert v.folder_digest(build(tmp_path / 'points', '{"mean": [1.0]}', value=1.01)) != ref
    assert v.folder_digest(build(tmp_path / 'stats', '{"mean": [1.5]}')) != ref


def test_expected_digests_cover_cache_and_all_seeds():
    import json
    expected = json.loads((ROOT / 'scripts/expected_data_sha256.json').read_text())
    assert any(name.startswith('cache/') for name in expected)
    for seed in (2, 4, 8, 16, 32):
        assert sum(name.endswith(f'_seed{seed}') for name in expected) == 3  # fixed, per-channel, source flag
