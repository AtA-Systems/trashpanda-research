"""Synthetic reservation checks; no saved panels or model outputs."""
from copy import deepcopy
import random

import pytest

from scripts import e14_data as data, role_data


def quartet(group, held=False):
    rng = random.Random(98)
    return role_data.intervene(rng, role_data.sample(rng, group, held))


def test_support_and_targets():
    support = data.finite_support(set(), set(), set())
    assert support['one']['total'] == 9408
    assert support['variables']['total'] == 18816
    assert sum(support['shared_branching_before_exclusions'].values()) == 70 * 6 * 40320
    assert tuple(data.COUNTS) == ('test', 'validation', 'en', 'es')
    assert data.COUNTS['test'] == dict.fromkeys(role_data.GROUPS[:4], 256)
    assert data.COUNTS['validation'] == dict.fromkeys(role_data.GROUPS[:4], 128)
    assert data.COUNTS['en'] == data.COUNTS['es'] == dict(
        variables=2048, one=512, early=20000, late=20000)


@pytest.mark.parametrize('group', data.TRAIN)
@pytest.mark.parametrize('index', [0, 2, 3])
def test_all_facts_protected_even_when_reordered(group, index):
    rows = quartet(group)
    prior = deepcopy(rows[index])
    prior['instructions' if group == 'variables' else 'edges'].reverse()
    collision = {data.fact_id(prior)}
    with pytest.raises(ValueError, match='collision'):
        data.check(rows, 'validation', group, collision, set())
    if group == 'one':
        data.check(rows, 'validation', group, set(), collision)
    else:
        with pytest.raises(ValueError, match='Historical'):
            data.check(rows, 'validation', group, set(), collision)
    # Neither training source may take a previously reserved edit as its base.
    for source in ('en', 'es'):
        with pytest.raises(ValueError, match='collision'):
            data.check([prior, rows[index]], source, group, collision, set())


def test_history_includes_every_13d_pool_and_edit(monkeypatch):
    rng = random.Random(532)
    old = {name: {group: [role_data.intervene(rng, role_data.sample(rng, group, False))]
                  for group in data.TRAIN} for name in data.COUNTS}
    monkeypatch.setattr(data.d13_data, 'COUNTS', dict.fromkeys(old, 1))
    calls = []

    def ledger():
        calls.append(1)
        return {'scored'}

    def nested():
        data.query_data.history().add('temporary')
        return data.query_data.history(), {'trained'}

    monkeypatch.setattr(data.query_data, 'history', ledger)
    monkeypatch.setattr(data.d13_data, 'history', nested)
    monkeypatch.setattr(data.d13_data, 'generate', lambda: old)
    scored, trained, previous = data.history()
    assert calls == [1] and data.query_data.history is ledger
    assert scored == {'scored'} and trained == {'trained'}
    assert len(previous) == 48
    assert all(data.fact_id(t) in previous for groups in old.values()
               for rows in groups.values() for t in rows[0])
    old['es'] = old['en']
    with pytest.raises(ValueError, match='inventory'):
        data.history()


def test_packing_is_exact_not_greedy():
    # The first reservation would block all three others.
    triples = [(1, 2, 3), (1, 4, 5), (2, 6, 7), (3, 8, 9)]
    assert data.packing_size(triples) == 3
    assert data.packing_size([]) == 0
    assert data.packing_size([(1, 2, 3), (2, 3, 4)]) == 1


def test_lookup_capacity_enumerates_unused_replacements(monkeypatch):
    monkeypatch.setattr(data.tasks, 'ENTITIES', ('e0', 'e1', 'e2'))
    monkeypatch.setattr(data.tasks, 'VALUES', ('v0', 'v1', 'v2', 'v3'))
    keep = {('v0', 'v1', 'v2'), ('v1', 'v0', 'v2'), ('v0', 'v3', 'v2')}
    monkeypatch.setattr(data, 'fact_id', lambda t: tuple(row[2] for row in t['instructions']) in keep)
    assert data.lookup_capacity({False}) == dict(candidate_triples=1, maximum_disjoint=1, required=384)
    keep.remove(('v0', 'v3', 'v2'))
    assert data.lookup_capacity({False})['maximum_disjoint'] == 0


def test_invalid_quartet_and_training_edits():
    rows = quartet('early', True)
    with pytest.raises(ValueError, match='residue'):
        data.check(rows, 'validation', 'early', set(), set())
    with pytest.raises(ValueError, match='branch'):
        data.check(rows, 'test', 'late', set(), set())
    with pytest.raises(ValueError, match='edit count'):
        data.check(rows, 'en', 'early', set(), set())
    rows[2], rows[3] = rows[3], rows[2]
    with pytest.raises(ValueError, match='intervention'):
        data.check(rows, 'test', 'early', set(), set())


def test_replay_counts_exposure_and_fail_on_shortfall():
    counts = {split: dict.fromkeys(data.TRAIN, 3) for split in data.COUNTS}
    rng = random.Random(data.SEEDS['test'])
    first = role_data.intervene(rng, role_data.sample(rng, 'one', True))
    trained = {data.fact_id(first[0]), data.fact_id(first[3])}
    result = data.reserve(set(), trained, counts)
    assert result == data.reserve(set(), trained, counts)
    assert result['feasible'] and result['distinct_facts'] == 4 * 3 * (3 + 3 + 1 + 1)
    cell = result['pools']['test']['one']
    assert cell['exposed'] == dict(base=1, relevant=0, irrelevant=1)
    assert cell['unexposed'] == dict(base=2, relevant=3, irrelevant=2)
    assert len({c['sha256'] for groups in result['pools'].values() for c in groups.values()}) == 16
    failed = data.reserve({data.fact_id(first[2])}, trained, counts, limit=1)
    assert not failed['feasible'] and failed['distinct_facts'] > 0
    assert list(failed['pools']) == list(data.COUNTS)
    assert failed['pools']['test']['one']['accepted'] == 0
