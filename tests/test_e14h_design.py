import pytest
from scripts import e14h_design as h, e14_refit, e14_data, e14g_diagnostic


def test_roster():
    p = h.plan()
    assert p['g1'] == e14g_diagnostic.PLAN
    assert h.KEYS == ('14D-15001','14D-15009','14F-refit-17108')
    assert len({j['key'] for j in p['jobs']}) == 15
    assert [j['routes'] for j in p['jobs'][::5]] == [114000,114002,117002]
    assert [j['deck'] for j in p['jobs'][::5]] == [115001,115009,117108]
    assert p['totals'] == dict(fits=15,updates=133302,presentations=8531328,checkpoints=33,
                               screens=3*(5*len(h.checks('keep-hold'))+11),integration_cells=120)
    for j in p['jobs']:
        assert j['updates']*2 == j['end']-j['origin']
        assert set(j['saves']) <= set(h.checks(j['arm']))
        assert h.checks(j['arm'])[0] == (j['origin']-19228)//2
        assert h.checks(j['arm'])[-1] == 8364
        assert (j['initial_optimizer']=='fresh') == j['arm'].startswith('fresh')


def test_replay_counts_without_examples():
    # Original route shuffles and deck lengths; no historical examples or checkpoint access.
    empty = {s:{g:[()]*n for g,n in e14_data.TRAIN.items()} for s in ('en','es')}
    for j in h.plan()['jobs'][::5]:
        stream = e14_refit._Replay(empty,dict(j,size=64,start=2500,role='encoder'),dict(sampler_seed=j['routes']))
        for end,n in [(14000,5750),(19228,2614),(27592,4182),(35956,4182)]:
            assert sum(stream.next() is not None for _ in range(end-stream.step)) == n


def test_schedules():
    for a in h.ARMS:
        assert h.rate(a,64) == .0003 and h.rate(a,8364) == 0.
        assert all(h.rate(a,n) >= h.rate(a,n+1) >= 0 for n in range(64,8364))
    for style in ('cosine','hold'):
        assert all(h.rate('keep-'+style,n) == h.rate('fresh-'+style,n) for n in range(1,8365))
    assert h.rate('early-hold',-2613) == h.rate('early-hold',0) == h.rate('keep-hold',6691) == .0003
    assert h.rate('keep-hold',1) == .0003/64 and h.rate('keep-cosine',4182) < .00016
    for arm,n in [('keep-hold',0),('early-hold',-2614),('fresh-cosine',8365),('unknown',1)]:
        with pytest.raises(ValueError):
            h.rate(arm,n)


def test_no_substitution():
    outcomes = {a:dict.fromkeys(h.KEYS,True) for a in h.ARMS}
    assert h.decision(outcomes)['candidate'] == 'keep-hold'
    outcomes['keep-hold'][h.KEYS[0]] = False
    assert h.decision(outcomes)['candidate'] is None
    outcomes['keep-hold'][h.KEYS[0]] = 1
    with pytest.raises(ValueError):
        h.decision(outcomes)
    del outcomes['keep-hold']
    with pytest.raises(ValueError):
        h.decision(outcomes)
