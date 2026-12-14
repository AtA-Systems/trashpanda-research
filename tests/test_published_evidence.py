"""Verify the published studies offline, without checkpoints or training."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/cognition'
STUDIES = ['interchangeable-bits',
           *(f'swaps/{s}' for s in ('architecture', 'core', 'composition', 'learned', 'transfer')),
           *(f'reasoning/{s}' for s in ('isolation', 'modalities', 'upgrade', 'tools', 'autonomy',
                                        'planning', 'lookahead', 'monolith'))]


def check_files(files):
    assert files
    for path, expected in files.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path


@pytest.mark.parametrize('study', STUDIES)
def test_study(study):
    folder = REPORTS / study
    active = 'plan-v2.json' if study == 'interchangeable-bits' else 'plan.json'
    plan = json.loads((folder / active).read_bytes())
    check_files(plan['source_files'])
    canonical = json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    receipt = json.loads((folder / 'complete.json').read_bytes())
    assert receipt['status'] == 'complete'
    results = (folder / 'results.json').read_bytes()
    assert hashlib.sha256(results).hexdigest() == receipt['results_sha256']
    assert json.loads(results)['plan'] == receipt['plan'] == hashlib.sha256(canonical).hexdigest()


def test_comparison_publication():
    manifest = json.loads((REPORTS / 'comparison/publication-manifest.json').read_bytes())
    check_files(manifest['files'])
    check_files(manifest['aggregation_source_files'])
