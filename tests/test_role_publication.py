"""Checkpoint-free 13B parameter and prediction audit."""
from math import sqrt
from statistics import mean, stdev

import pytest
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json
from scripts import role_data, role_stats, run_roles


def test_replay_roles():
    root = run_roles.PLAN.parent

    def read(name):
        return parse_json((root / name).read_bytes())

    receipt = read('complete.json')
    plan = read('plan.json')
    assert receipt['plan'] == run_roles.digest(run_roles.PLAN)
    assert 0 < receipt['seconds'] < plan['seconds']
    assert set(receipt['files']) == {'parameters.json','training.json','predictions.json','summary.json'}
    for name, expected in receipt['files'].items():
        assert run_roles.digest(root / name) == expected
    counts = read('parameters.json')
    assert counts == [counts[0]]*3
    c = counts[0]
    m = c['modules']
    assert sum(m.values()) == c['total'] == 7974773
    assert c['structured'] == c['projection'] + m['core'] + m['decoder_en'] == 2893614
    assert c['english'] + c['projection'] == 4056623
    assert c['english'] + c['projection'] + m['encoder_es'] + m['decoder_es'] == 6363484
    assert c['trainable'] == m['core'] + m['core_heads'] == 1708052
    seals = read('training.json')
    assert set(seals) == {f'{seed}-{arm}' for seed in range(3) for arm in ('mixed','separate')}
    assert len({x['weights'] for x in seals.values()}) == 6
    assert all(x['updates'] == plan['updates'] and x['trainable'] == c['trainable'] for x in seals.values())
    tests = role_data.generate()['test']
    runs = read('predictions.json')
    actual = role_stats.summarize(tests, runs)
    saved = read('summary.json')
    assert set(saved) == set(role_data.GROUPS)
    for j, group in enumerate(role_data.GROUPS):
        assert actual[group]['arms'] == saved[group]['arms']
        diffs = []
        for i in range(j*128,(j+1)*128):
            gold = [execute(t)[0] for t in tests[i][:2]]
            def successes(arm):
                return sum([p['answer'] for p in r[arm][i][:2]] == gold for r in runs)
            diffs.append((successes('separate')-successes('mixed'))/3)
        estimate = saved[group]['delta']
        assert estimate['n'] == 128
        assert estimate['value'] == pytest.approx(mean(diffs), abs=1e-12)
        assert estimate['se'] == pytest.approx(stdev(diffs)/sqrt(128), abs=1e-12)
        for field in ('value','se','ci'):
            assert estimate[field] == pytest.approx(actual[group]['delta'][field], rel=0, abs=1e-12)
