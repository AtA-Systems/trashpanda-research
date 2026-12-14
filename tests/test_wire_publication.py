"""13C2: verify frozen data and independently replay all paired contrasts."""
from math import sqrt
from statistics import mean, stdev

import pytest
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json
from scripts import run_wire, wire_data, wire_stats
from scripts.query_data import fact_id


def test_replay_wire():
    root = run_wire.PLAN.parent

    def read(name):
        return parse_json((root / name).read_bytes())

    receipt = read('complete.json')
    plan = read('plan.json')
    assert receipt['plan'] == run_wire.digest(run_wire.PLAN)
    assert 0 < receipt['seconds'] < plan['seconds'] and receipt['peak_rss_kib'] > 0
    assert set(receipt['files']) == {'calibration.json','training.json','predictions.json','summary.json'}
    for name, digest in receipt['files'].items():
        assert run_wire.digest(root / name) == digest
    data = wire_data.generate()
    assert run_wire.manifest(data) == plan
    pairs = [p for stream in data['train'] for b in stream for p in b]+data['test']+data['calibration']
    assert len({fact_id(a) for a,b in pairs}) == len(pairs) == 10560
    assert all(fact_id(a)==fact_id(b) and execute(a)[0]!=execute(b)[0] for a,b in pairs)
    assert len(data['calibration']) == 192
    calibration = read('calibration.json')
    training = read('training.json')
    assert len(calibration) == 6 and len(training) == 12
    assert len({r['weights'] for r in training.values()}) == 12
    for seed in range(3):
        for i in (256,512):
            m = calibration[f'{seed}-{i}']
            assert .99 <= m['exact'] <= 1 and m['classifier'] == m['decoded'] == 18
            assert .98 <= m['rms'] <= 1.02
            for o in (256,512):
                cell = training[f'{seed}-{i}-{o}']
                assert cell['flops'] > 0 and len(cell['curve']) == 16
                assert cell['input_adapter'] == (i+1)*512
                assert cell['answer_adapter'] == 513*o
                assert cell['core'] == 6027522+(i-256)*512+(o-256)*513
    test = data['test']
    runs = read('predictions.json')
    actual = wire_stats.summarize(test,runs)
    saved = read('summary.json')
    assert set(saved) == set(wire_data.GROUPS)
    weights = {'input':(-.5,-.5,.5,.5),'output':(-.5,.5,-.5,.5),
               'interaction':(1,-1,-1,1),'both':(-1,0,0,1)}
    for j,group in enumerate(wire_data.GROUPS):
        assert saved[group]['cells'] == actual[group]['cells']
        diffs = {key:[] for key in weights}
        for idx in range(j*128,(j+1)*128):
            gold = [execute(t)[0] for t in test[idx]]
            counts = [sum([p['answer'][7] for p in r[k][idx]] == gold for r in runs)
                      for k in ('256-256','256-512','512-256','512-512')]
            for key,coef in weights.items():
                diffs[key].append(sum(x*y for x,y in zip(counts,coef,strict=True))/3)
        for key,values in diffs.items():
            estimate = saved[group]['contrasts'][key]
            assert estimate['n'] == 128
            assert estimate['value'] == pytest.approx(mean(values),abs=1e-12)
            assert estimate['se'] == pytest.approx(stdev(values)/sqrt(128),abs=1e-12)
            for field in ('value','se','ci'):
                assert estimate[field] == pytest.approx(actual[group]['contrasts'][key][field],abs=1e-12,rel=0)
