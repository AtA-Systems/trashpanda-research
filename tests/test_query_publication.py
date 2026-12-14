"""13A inference-free replay and independent world-level contrast checks."""
from math import sqrt
from statistics import mean, stdev

import pytest
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json
from scripts import query_data, query_stats, run_query


def test_replay_query_training():
    root = run_query.PLAN.parent

    def read(name):
        return parse_json((root / name).read_bytes())

    receipt = read('complete.json')
    plan = read('plan.json')
    assert receipt['plan'] == run_query.digest(run_query.PLAN)
    assert 0 < receipt['seconds'] < plan['seconds']
    assert set(receipt['files']) == {'training.json','predictions.json','summary.json'}
    for filename, expected in receipt['files'].items():
        assert run_query.digest(root / filename) == expected
    seals = read('training.json')
    assert set(seals) == {f'{seed}-{arm}' for seed in range(3) for arm in ('repeat','paired')}
    assert len({x['weights'] for x in seals.values()}) == 6
    assert len({x['trainable'] for x in seals.values()}) == 1
    assert all(x['updates'] == plan['updates'] for x in seals.values())
    pairs = query_data.generate()['test']
    runs = read('predictions.json')
    replay = query_stats.summarize(pairs, runs)
    saved = read('summary.json')
    assert set(saved) == set(query_data.GROUPS)
    for j, group in enumerate(query_data.GROUPS):
        assert saved[group]['arms'] == replay[group]['arms']
        for key, estimate in replay[group]['contrasts'].items():
            a, b = key.split('-')
            deltas = []
            for i in range(j*256, (j+1)*256):
                gold = [execute(t)[0] for t in pairs[i]]
                deltas.append(sum((r[a][i] == gold) - (r[b][i] == gold) for r in runs)/3)
            assert estimate['value'] == pytest.approx(mean(deltas), abs=1e-12)
            assert estimate['se'] == pytest.approx(stdev(deltas)/sqrt(256), abs=1e-12)
            published = saved[group]['contrasts'][key]
            assert estimate['n'] == published['n'] == 256
            for field in ('value','se','ci'):
                assert estimate[field] == pytest.approx(published[field], rel=0, abs=1e-12)
