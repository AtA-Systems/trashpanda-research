"""Synthetic 14H evidence, sharing G2's control roster and mask builders."""
from copy import deepcopy
import json

import pytest

from scripts import e14h_design as design
from scripts.e14h_decision import reduce
from tests.test_e14g_decision import FULL, cell, evidence, local


def observation(arm, n, origin):
    labels = {f'l{i}': dict(n=64 if not i else 0, mse=None if i else 0.) for i in range(8)}
    screen = local(64)
    interval = None if n == origin else .1
    return dict(step=n, updates=n-origin, elapsed=float(n-origin), local=screen, peak=['one', 0],
                wrong={t: [0]*32 for t in screen['groups']}, train_loss=interval, grad_norm=interval,
                lr=None if n == origin else design.rate(arm, n),
                by_label=dict(early=labels, late=deepcopy(labels)))


@pytest.fixture
def study(evidence):
    originals, g2 = evidence
    results = []
    for job in design.plan()['jobs']:
        audit = deepcopy(g2[0]['audit'])
        audit['isolated'] = None
        checks = design.checks(job['arm'])
        history = [observation(job['arm'], n, checks[0]) for n in checks]
        results.append(dict(job=job, audit=audit, history=history))
    return originals, results


def miss(record):
    for g in record['groups'].values():
        g['loss'] = .001
    record.update(loss=.001, certified=False)


def test_complete(study):
    report = reduce(*study)
    assert report['candidate'] == 'keep-hold'
    assert report['arm_passes'] == dict.fromkeys(design.ARMS, 3)
    assert report['counts'] == dict(design.plan()['totals'], originals=20, original_passes=17,
                                     unchanged_passes=17, fit_passes=15)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    next(r for r in study[0].values() if r['action'] == 'keep')['audit'] = 'reject'
    assert reduce(*study)['candidate'] is None


def test_no_netting_or_secondary_substitution(study):
    for r in study[1][:5]:
        r['audit']['cells']['late']['es']['incumbent'] = cell('late', FULL ^ 0xff)
    pair = study[1][0]['audit']['cells']['late']['es']
    pair['refit'] = cell('late', FULL ^ 0xf01, FULL ^ 1, 1)
    out = reduce(*study)['results'][0]['cells']['late']['es']
    assert out['passed'] and [out[k] for k in ('broken', 'fixed', 'retained', 'still_wrong')] == [4, 7, 84, 1]
    pair['refit'] = cell('late', FULL ^ 0x1f00)
    study[1][1]['audit']['cells']['one']['en']['refit'] = cell('one', form=FULL ^ 3)
    miss(study[1][2]['audit']['V'])
    report = reduce(*study)
    assert list(report['arm_passes'].values()) == [2, 2, 2, 3, 3]
    assert report['candidate'] is None


def test_observation_bounds_and_censoring(study):
    first, early = study[1][0], study[1][4]
    for row in first['history']:
        miss(row['local'])
    miss(first['audit']['S'])
    for row in early['history']:
        if row['step'] in (0, 256, 1280):
            miss(row['local'])
    runs = reduce(*study)['results']
    assert runs[0]['trajectory']['right_censored'] and not runs[0]['trajectory']['terminal']
    assert runs[0]['early_prefix'] is None
    assert runs[4]['early_prefix']['first_pass'] == -2614
    t = runs[4]['trajectory']
    assert (t['first_pass'], t['first_sustained'], t['confirmed_at']) == (64, 512, 1024)
    assert t['relapses'] == [[-256, 0], [64, 256], [1024, 1280]]
    assert t['crossings'] == [[0, 64], [256, 512], [1280, 1536]]
    assert t['terminal'] and not t['right_censored']


@pytest.mark.parametrize('damage', [
    lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0]['history'].pop(),
    lambda rs: rs[0]['audit'].update(isolated=True), lambda rs: miss(rs[0]['audit']['S']),
    lambda rs: rs[0]['audit']['cells']['early']['en']['refit'].update(paired='0'*24),
    lambda rs: rs[1]['audit']['cells']['one']['en'].update(incumbent=cell('one', 0)),
    lambda rs: rs[0]['history'][0].update(lr=0.),
    lambda rs: rs[0]['history'][1].update(step=65),
    lambda rs: rs[0]['history'][1].update(updates=64.),
    lambda rs: rs[0]['history'][1].update(lr=.1),
    lambda rs: rs[0]['history'][1].update(grad_norm=float('nan')),
    lambda rs: rs[0]['history'][2].update(elapsed=0.),
    lambda rs: rs[0]['history'][2].update(peak=['late', 1]),
    lambda rs: rs[0]['history'][2]['local'].update(certified=False),
    lambda rs: rs[0]['history'][2]['wrong']['one'].__setitem__(0, 1),
    lambda rs: rs[0]['history'][2]['by_label']['late']['l0'].update(mse=.1),
    lambda rs: rs[0]['history'][2]['by_label']['late']['l1'].update(mse=0.),
    lambda rs: rs[0]['history'][2]['by_label']['late'].pop('l7'),
])
def test_tampering(study, damage):
    damage(study[1])
    with pytest.raises(ValueError):
        reduce(*study)
