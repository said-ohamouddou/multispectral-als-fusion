"""Content fingerprints for paper data and the implementation used by a run."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprints():
    files = [ROOT / 'main.py']
    for directory in ('backbonds', 'datasets', 'tools', 'utils', 'preprocessing'):
        files.extend((ROOT / directory).rglob('*.py'))
    return {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(files)}


CHANGES_FILE = ROOT / 'PROVENANCE_CHANGES.json'


def documented_changes():
    """Code changes made after runs were trained, each reviewed and justified in PROVENANCE_CHANGES.json.

    Format: {"changes": [{"file": ..., "from": sha256 | null, "to": sha256 | null, "reason": ...}]};
    null means the file did not exist (added) or no longer exists (removed).
    """
    import json
    if not CHANGES_FILE.exists():
        return []
    return json.loads(CHANGES_FILE.read_text())['changes']


def certify_source(recorded):
    """Problems ([] if none) between a run's recorded fingerprints and the current code.

    A file may differ only through a chain of documented changes from the recorded hash to the
    current one; any other difference (or a missing record) fails, as the exact-match check did.
    """
    if not recorded:
        return ['run has no recorded implementation fingerprints']
    current = source_fingerprints()
    steps = {}
    for change in documented_changes():
        steps.setdefault(change['file'], {}).setdefault(change['from'], set()).add(change['to'])
    problems = []
    for name in sorted(set(recorded) | set(current)):
        start, goal = recorded.get(name), current.get(name)
        if start == goal:
            continue
        reached, frontier = {start}, [start]
        while frontier:
            frontier = [nxt for h in frontier for nxt in steps.get(name, {}).get(h, ()) if nxt not in reached]
            reached.update(frontier)
        if goal not in reached:
            problems.append(f'{name}: {(start or "absent")[:12]} -> {(goal or "absent")[:12]} is not a documented change')
    return problems
