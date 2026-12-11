"""Integrity of the published, immutable Milestone 1 research evidence."""
import hashlib
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


def test_milestone_reports_match_completion_receipts():
    summary = json.loads((ROOT / 'reports/cognition/milestone-1/summary.json').read_bytes())
    status = json.loads((ROOT / 'reports/cognition/status.json').read_bytes())
    expected = [
        '23cdd62fa2e1a1b45a020daa861588e2171eb59e13492f3e8061a49da803747f',
        '651c70a2ee04bb45db03f797cad19ef10cb6a32a59ad2317f0f614869ad61921',
        'f4c0eb3f0f98e3c4c239c0cccf362407ecfcbaa6f515aa43aadf590e8f0b32fa',
    ]
    assert [run['seed'] for run in summary['runs']] == [0, 1, 2]
    assert sum(run['counters']['updates'] for run in summary['runs']) == 66000
    plan_hash = hashlib.sha256((ROOT / status['frozen_gpu_plan']).read_bytes()).hexdigest()
    for run, indexed, original_hash in zip(summary['runs'], status['research_runs'], expected, strict=True):
        raw = (ROOT / run['report']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == original_hash == run['report_sha256'] == indexed['report_sha256']
        report = json.loads(raw)
        assert report['seed'] == run['seed'] == indexed['seed']
        assert report['checkpoint'] == run['checkpoint_id'] == indexed['checkpoint_id']
        assert report['plan_sha256'] == plan_hash
        assert report['evidence'] == 'partial_single_seed'
        assert all(value is None for value in report['gates'].values())
        assert run['counters']['updates'] == 22000
        assert run['drive_archive'].endswith(f"seed-{run['seed']}/boundary-11-00000.tar.gz")


def test_milestone_descriptive_means_are_reproducible():
    summary = json.loads((ROOT / 'reports/cognition/milestone-1/summary.json').read_bytes())
    reports = [json.loads((ROOT / run['report']).read_bytes()) for run in summary['runs']]
    for metric, value in summary['descriptive_seed_means'].items():
        assert value == pytest.approx(sum(report['seed_metrics'][metric] for report in reports) / 3)
    assert summary['total_training_step_seconds'] == pytest.approx(sum(run['counters']['wall_seconds'] for run in summary['runs']))
    assert summary['total_evaluation_seconds'] == pytest.approx(sum(report['wall_seconds'] for report in reports))
