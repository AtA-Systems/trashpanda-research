"""13C offline replay, independent world-level differences and endpoint checks."""
from math import sqrt
from statistics import mean, stdev

import pytest
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json
from scripts import capacity_data, capacity_stats, run_capacity


def test_replay_capacity():
    root = run_capacity.PLAN.parent

    def read(name):
        return parse_json((root / name).read_bytes())

    receipt = read('complete.json')
    plan = read('plan.json')
    assert receipt['plan'] == run_capacity.digest(run_capacity.PLAN)
    assert 0 < receipt['seconds'] < plan['seconds'] and receipt['peak_rss_kib'] > 0
    assert set(receipt['files']) == {'training.json','predictions.json','summary.json'}
    for name, digest in receipt['files'].items():
        assert run_capacity.digest(root / name) == digest
    training = read('training.json')
    assert len(training) == 6
    seals = set()
    for seed in range(3):
        for width, count in [(256,1703426),(512,6027522)]:
            run = training[f'{seed}-{width}']
            assert run['core'] == count and run['trainable'] == count+18*(width+1)
            assert run['wire'] == 256 and len(run['curve']) == 16
            assert set(run['checkpoints']) == {str(i) for i in plan['budgets'][str(width)]}
            last = 0
            for n in plan['budgets'][str(width)]:
                checkpoint = run['checkpoints'][str(n)]
                assert last < checkpoint['seconds'] < receipt['seconds']
                last = checkpoint['seconds']
                assert checkpoint['weights'] != run['initial']
                seals.add(checkpoint['weights'])
    assert len(seals) == 15
    assert abs(725*plan['flops']['256']/(200*plan['flops']['512'])-1) < .001
    pairs = capacity_data.generate()['test']
    runs = read('predictions.json')
    actual = capacity_stats.summarize(pairs,runs,plan['flops'])
    saved = read('summary.json')
    assert set(saved) == set(capacity_data.GROUPS)
    contrasts = {'width_short':('512-200','256-200'), 'width_long':('512-800','256-800'),
                 'compute':('512-200','256-725'), 'duration_small':('256-800','256-200'),
                 'duration_wide':('512-800','512-200')}
    for j,group in enumerate(capacity_data.GROUPS):
        assert saved[group]['cells'] == actual[group]['cells']
        for key,(first,second) in contrasts.items():
            diffs = []
            for i in range(j*128,j*128+128):
                gold = [execute(t)[0] for t in pairs[i]]
                def successes(arm):
                    return sum([p['answer'][7] for p in r[arm][i]] == gold for r in runs)
                diffs.append((successes(first)-successes(second))/3)
            estimate = saved[group]['contrasts'][key]
            assert estimate['n'] == 128
            assert estimate['value'] == pytest.approx(mean(diffs), abs=1e-12)
            assert estimate['se'] == pytest.approx(stdev(diffs)/sqrt(128), abs=1e-12)
            for field in ('value','se','ci'):
                assert estimate[field] == pytest.approx(actual[group]['contrasts'][key][field], abs=1e-12, rel=0)
