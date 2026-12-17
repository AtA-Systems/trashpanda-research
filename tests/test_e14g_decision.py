"""Synthetic certificates and world masks only."""
from copy import deepcopy
import json

import pytest

from scripts import e14g_design
from scripts.e14g_decision import reduce


FULL = (1 << 96)-1


def local(n):
    groups = {t: dict(loss=.0005, wrong_validity=0, mse=[0.]*32,
                      valid=([n]*k+[0]*(16-k))*2)
              for t, k in zip(e14g_design.TASKS, (2, 6, 6, 3))}
    return dict(groups=groups, loss=.0005, wrong_validity=0, max_slot_mse=0., certified=True)


def cell(task, hits=FULL, form=FULL, exhausted=0):
    h = f'{hits:024x}'
    masks = [h, 'f'*24]
    result = dict(bits=masks, paired=h, form_bits=[f'{form:024x}', 'f'*24],
                  exhausted_bits=[f'{exhausted:024x}', '0'*24], form=96+form.bit_count(),
                  exhausted=exhausted.bit_count())
    if task != 'one':
        masks.extend(['0'*24, 'f'*24])
        result['all_four'] = '0'*24
    return result


@pytest.fixture
def evidence():
    plan = e14g_design.plan()
    targets = {s: k for _, s, _, k in plan['cases']}
    originals = {}
    for source in plan['sources']:
        key = source['key']
        detail = {t: {d: dict(broken=0, fixed=0) for d in ('en', 'es')} for t in e14g_design.TASKS}
        originals[key] = dict(action='repair' if key in targets else 'keep', slot=targets.get(key),
                              audit='keep', max_broken=0, min_form=192, integration=True, detail=detail)
    results = []
    for job in plan['jobs']:
        cells = {t: {d: dict(incumbent=cell(t), refit=cell(t)) for d in ('en', 'es')}
                 for t in e14g_design.TASKS}
        audit = dict(S=local(64), V=local(192), cells=cells, parent_sha='a'*64, source_sha='b'*64,
                     component_sha='c'*64, anchor_sha='d'*64,
                     isolated=None if job['arm'] == 'continue-all' else True)
        results.append(dict(job=job, audit=audit, terminal=deepcopy(audit['S'])))
    return originals, results


def test_complete_and_preference(evidence):
    report = reduce(*evidence)
    assert len(report['results']) == 18
    assert report['nomination'] == 'continue-row'
    assert report['counts'] == dict(originals=20, repaired=18, original_passes=17, repaired_passes=18,
                                    unchanged_passes=17, audited_cells=304, updates=18432,
                                    presentations=1179648)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_world_transitions_and_no_netting(evidence):
    _, results = evidence
    for r in results[:3]:
        r['audit']['cells']['late']['es']['incumbent'] = cell('late', FULL ^ 0xff)
    pair = results[0]['audit']['cells']['late']['es']
    pair['refit'] = cell('late', FULL ^ 0xf01, FULL ^ 1, 1)
    out = reduce(*evidence)['results'][0]['cells']['late']['es']
    assert out['passed'] and [out[k] for k in ('broken', 'fixed', 'retained', 'still_wrong')] == [4, 7, 84, 1]
    pair['refit'] = cell('late', FULL ^ 0x1f00)
    assert reduce(*evidence)['nomination'] == 'reset-row'
    # A forced control misses form by one. Full tuning is never nominated.
    results[16]['audit']['cells']['one']['en']['refit'] = cell('one', form=FULL ^ 3)
    report = reduce(*evidence)
    assert report['arm_passes'] == {'continue-row': 5, 'reset-row': 5, 'continue-all': 6}
    assert report['nomination'] is None


@pytest.mark.parametrize('miss', ['local', 'broken', 'form'])
def test_unchanged_block(evidence, miss):
    originals, _ = evidence
    key = next(k for k, v in originals.items() if v['action'] == 'keep')
    g = originals[key]
    if miss == 'local':
        g['audit'] = 'reject'
    elif miss == 'broken':
        g['max_broken'] = g['detail']['early']['en']['broken'] = 5
        g['integration'] = False
    else:
        g.update(min_form=190, integration=False)
    report = reduce(*evidence)
    assert not report['unchanged'][key] and report['nomination'] is None


@pytest.mark.parametrize('split', ['S', 'V'])
@pytest.mark.parametrize('metric', ['loss', 'mse', 'validity'])
def test_local_boundary(evidence, split, metric):
    r = evidence[1][0]
    c = r['audit'][split]
    if metric == 'loss':
        for g in c['groups'].values():
            g['loss'] = .001
        c['loss'] = .001
    elif metric == 'mse':
        c['groups']['variables']['mse'][18] = c['max_slot_mse'] = .005
    else:
        c['groups']['one']['wrong_validity'] = c['wrong_validity'] = 1
    r['terminal'] = deepcopy(r['audit']['S'])
    with pytest.raises(ValueError, match='certificate'):
        reduce(*evidence)
    c['certified'] = False
    r['terminal'] = deepcopy(r['audit']['S'])
    assert reduce(*evidence)['nomination'] == 'reset-row'


@pytest.mark.parametrize('damage', [
    lambda rs: rs.pop(), lambda rs: rs.reverse(), lambda rs: rs[0]['job'].update(stress=0),
    lambda rs: rs[0]['audit'].update(isolated=False), lambda rs: rs[2]['audit'].update(isolated=True),
    lambda rs: rs[1]['terminal']['groups']['one']['mse'].__setitem__(0, .0001),
    lambda rs: rs[0]['audit']['V'].update(groups=local(64)['groups']),
    lambda rs: rs[0]['audit']['V']['groups']['one'].update(loss=float('nan')),
    lambda rs: rs[0]['audit']['V']['groups']['one']['mse'].__setitem__(2, .001),
    lambda rs: rs[0]['audit']['V']['groups']['early'].update(wrong_validity=False),
    lambda rs: rs[0]['audit']['cells']['one'].pop('es'),
    lambda rs: rs[1]['audit']['cells']['late']['en']['incumbent']['bits'].__setitem__(3, '0'*24),
])
def test_incomplete_or_drift(evidence, damage):
    damage(evidence[1])
    with pytest.raises(ValueError):
        reduce(*evidence)


@pytest.mark.parametrize('patch', [dict(paired='0'*24), dict(all_four='f'*24), dict(form=191),
    dict(bits=['F'*24]*4), dict(bits=['f'*24]*2), dict(exhausted=False),
    dict(form_bits=['0'*25]*2, form=0), dict(exhausted_bits=['f'*24]*2, exhausted=192),
    dict(exhausted_bits=['f'*24]*2, exhausted=192, form_bits=['0'*24]*2, form=0)])
def test_corrupt_masks(evidence, patch):
    evidence[1][-1]['audit']['cells']['variables']['es']['refit'].update(patch)
    with pytest.raises(ValueError):
        reduce(*evidence)
