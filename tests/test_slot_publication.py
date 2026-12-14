"""Recompute 12B summaries from published predictions; no model or device required."""
import pytest

from trashpanda.provenance.core import parse_json
from scripts import run_slots, slot_stats, slot_worlds


def test_slot_publication():
    root = run_slots.PLAN.parent
    receipt = parse_json((root / 'complete.json').read_bytes())
    assert receipt['plan'] == run_slots.digest(run_slots.PLAN)
    assert set(receipt['files']) == {'summary.json', 'seed-0.json', 'seed-1.json', 'seed-2.json'}
    for name, sha in receipt['files'].items():
        assert run_slots.digest(root / name) == sha
    plan = parse_json(run_slots.PLAN.read_bytes())
    assert 0 < receipt['seconds'] < plan['seconds']
    runs = []
    for seed, expected in enumerate(plan['checkpoints']):
        run = parse_json((root / f'seed-{seed}.json').read_bytes())
        assert run['weights'] == expected['weights']
        assert len(run['rows']) == plan['rows']
        runs.append(run)
    actual = slot_stats.summarize(slot_worlds.generate(), runs)
    saved = parse_json((root / 'summary.json').read_bytes())
    assert len(actual['cells']) == 90
    assert actual['cells'] == saved['cells']
    assert actual['fork_pairs'] == saved['fork_pairs']
    assert all(pair['n'] == 576 for pair in actual['fork_pairs'].values())
    for group, result in actual['groups'].items():
        expected = saved['groups'][group]
        assert result['scores'] == expected['scores']
        for key, estimate in result['contrasts'].items():
            original = expected['contrasts'][key]
            assert estimate['clusters'] == original['clusters'] == 96
            for metric in ('ci', 'value', 'se'):
                assert estimate[metric] == pytest.approx(original[metric], abs=1e-12, rel=0)
