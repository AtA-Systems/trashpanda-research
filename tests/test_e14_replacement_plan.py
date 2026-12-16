from copy import deepcopy

import pytest

from scripts.e14_confirmation import trials
from scripts.e14_replacement_plan import replacements

CONFIGS = {'S': 2, 'J': 1, 'J0': 0, 'M': 1, 'M+': 0}


@pytest.mark.parametrize('size,blocks', [(16, 5), (64, 100)])
def test_every_c_parent_and_only_its_routed_continuation(size, blocks):
    jobs = trials(size, blocks, CONFIGS)
    original = deepcopy(jobs)
    ledger = replacements(jobs)
    assert jobs == original
    assert replacements(jobs[::-1]) == ledger
    assert [r['seed'] for r in ledger] == list(range(15000, 15000 + 4 * blocks))
    assert len({r['key'] for r in ledger}) == 4 * blocks
    parents = [t for t in jobs if (t['endpoint'], t['arm']) == ('C', 'S')]
    for parent in parents:
        rows = [r for r in ledger if r['parent_key'] == parent['key']]
        assert {(r['role'], r['language']) for r in rows} == {
            ('encoder', 'en'), ('encoder', 'es'), ('decoder', 'en'), ('decoder', 'es')}
        for r in rows:
            assert r['parent_seed'] == parent['seed']
            assert (r['start'], r['end']) == (parent['start'], parent['end'])
            assert (r['config'], r['size']) == (2, size)
            assert r['updates'] * 2 == parent['end'] - parent['start']
            assert r['rows'] == r['updates'] * size


@pytest.mark.parametrize('bad', [None, [], [{}]])
def test_malformed(bad):
    with pytest.raises(ValueError):
        replacements(bad)


def test_complete_paired_plan_required():
    jobs = trials(64, 5, CONFIGS)
    for bad in (jobs[1:], jobs[:-1], jobs + jobs[:1], jobs[1:] + jobs[1:2],
                [t for t in jobs if t['seed'] != 14004],
                [t for t in jobs if t['endpoint'] == 'C']):
        with pytest.raises(ValueError):
            replacements(bad)


@pytest.mark.parametrize('field,value', [
    ('endpoint', 'D'), ('arm', 'other'), ('seed', 13999), ('seed', 14100),
    ('size', 32), ('size', 16), ('key', ''), ('start', 0), ('end', 2504),
    ('config', 1), ('recipe', []), ('stage_flops', 0),
])
def test_reject_modified_schedule(field, value):
    jobs = trials(64, 5, CONFIGS)
    parent = next(t for t in jobs if (t['endpoint'], t['arm']) == ('C', 'S'))
    parent[field] = value
    with pytest.raises(ValueError):
        replacements(jobs)
