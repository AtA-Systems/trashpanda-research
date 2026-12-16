"""Synthetic receipts and route histories only."""
import itertools
import json
import random

import pytest

from scripts import e14_confirmation as pc, e14_lock as lock, e14_plan as plan
from scripts.e14_d_ledger import verify


@pytest.fixture(scope='module')
def sample():
    jobs = pc.trials(64, 5, dict.fromkeys(plan.ARMS, 0))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lock, 'jobs', lambda: jobs)
        base = dict(phase='PC', start=lock.START, deadline=lock.DEADLINE, env=lock.ENV,
                    software=lock.SOFTWARE, pools=lock.POOLS, archive='3'*64, revision='1'*40)
        trials = lock.refits()
        receipts = {t['key']: dict(identity=dict(base=base, trial=t, step=t['end']), sha=lock.digest(t))
                    for t in jobs + trials}
        seal = lock.seal(base, receipts, True)
        histories = {}
        for t in trials:
            rows = histories[t['key']] = []
            parent = next(j for j in jobs if j['key'] == t['parent_key'])
            points = set(plan.checks(dict(t, arm='14D'))[0])
            updates = last = 0
            for block in range(t['start']//4, t['end']//4):
                routes = list(itertools.product(('en', 'es'), repeat=2))
                random.Random(f"{parent['sampler_seed']}:routes:{block}").shuffle(routes)
                for step, route in enumerate(routes, 4*block + 1):
                    updates += route[int(t['role'] == 'decoder')] == t['language']
                    if step in points:
                        rows.append(dict(step=step, updates=updates, loss=.2, paired=None, all_four=None,
                                         train_loss=.3 if updates > last else None, train_seconds=2.,
                                         validation_seconds=.5, parent_sha=seal['hashes'][parent['key']],
                                         anchor_sha=lock.digest(parent['seed']), tokenizer_sha=lock.digest(t['language']),
                                         component_sha=lock.digest([t['key'], step])))
                        last = updates
        yield seal, histories


def test_budgets(sample):
    seal, histories = sample
    result = verify(seal, histories)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert len(result['roles']) == 20
    assert result['totals']['updates'] == sum(t['updates'] for t in lock.refits())
    assert result['totals']['rows'] == 64 * result['totals']['updates']
    for key, rows in histories.items():
        role = result['roles'][key]
        assert role['train_seconds'] == 2 * len(rows)
        assert role['validation_seconds'] == .5 * len(rows)
        assert role['component_sha'] == rows[-1]['component_sha']
        assert role['checkpoint_sha'] == seal['hashes'][key]
        assert role['history_sha256'] == lock.digest(rows)


def test_scope_and_coverage(sample):
    seal, histories = sample
    key = next(iter(histories))
    pc_only = {k: v for k, v in seal['hashes'].items() if k not in histories}
    with pytest.raises(ValueError):
        verify(dict(seal, include_d=False, hashes=pc_only), histories)
    with pytest.raises(ValueError):
        verify(dict(seal, support='0'*64), histories)
    for bad in ({}, dict(histories, extra=[]), {**histories, key: histories[key][1:]},
                {**histories, key: tuple(histories[key])}):
        with pytest.raises(ValueError):
            verify(seal, bad)


@pytest.mark.parametrize('field,value', [
    ('step', 0), ('updates', 0), ('updates', True), ('loss', float('nan')),
    ('train_loss', None), ('train_loss', float('inf')), ('train_seconds', -1),
    ('validation_seconds', float('nan')), ('validation_seconds', False),
    ('parent_sha', '0'*64), ('anchor_sha', '0'*64), ('tokenizer_sha', '0'*64),
    ('component_sha', 'z'*64), ('component_sha', None),
])
def test_bad_intermediate_row(sample, field, value):
    seal, histories = sample
    key = next(iter(histories))
    rows = list(histories[key])
    rows[1] = {**rows[1], field: value}
    with pytest.raises(ValueError):
        verify(seal, {**histories, key: rows})


@pytest.mark.parametrize('field', ['anchor_sha', 'tokenizer_sha', 'parent_sha'])
def test_consistent_but_wrong_lineage(sample, field):
    seal, histories = sample
    key = list(histories)[2]
    rows = [{**row, field: 'a'*64} for row in histories[key]]
    with pytest.raises(ValueError):
        verify(seal, {**histories, key: rows})
