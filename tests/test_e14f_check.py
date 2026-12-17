"""Hand-built worlds only; no sampler or reservation data."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from scripts.e14f_check import check


def _cases(group):
    if group == 'variables':
        def lookup(target, values):
            return dict(family='variables', target=target, instructions=[
                ['set', 'e2', values[0]], ['set', 'e0', values[1]], ['set', 'e1', values[2]]])

        base = ['v2', 'v0', 'v1']
        return [lookup('e0', base), lookup('e1', base), lookup('e0', ['v2', 'v1', 'v0']),
                lookup('e0', ['v2', 'v0', 'v7'])]

    def graph(path, leaves=()):
        edges = [['e0', 'l1', 'e2'], ['e0', 'l0', 'e1']]
        for (src, label), dst in zip([('e1', 'l3'), ('e1', 'l4'), ('e2', 'l3'), ('e2', 'l4')], leaves):
            edges.append([src, label, dst])
        return dict(family='graph', start='e0', labels=path, edges=edges)

    if group == 'one':
        return [graph(['l0']), graph(['l1'])]
    base = ['e3', 'e4', 'e5', 'e6']
    if group == 'early':
        b, relevant, irrelevant = ['l1', 'l3'], ['e5', 'e4', 'e3', 'e6'], ['e3', 'e6', 'e5', 'e4']
    else:
        b, relevant, irrelevant = ['l0', 'l4'], ['e4', 'e3', 'e5', 'e6'], ['e3', 'e4', 'e6', 'e5']
    a = ['l0', 'l3']
    return [graph(a, base), graph(b, base), graph(a.copy(), relevant), graph(a.copy(), irrelevant)]


@pytest.mark.parametrize('group', ['one', 'early', 'late', 'variables'])
def test_ids_and_exclusions(group):
    cases = _cases(group)
    key = 'instructions' if group == 'variables' else 'edges'
    ids = tuple(sha256(json.dumps([t['family'], sorted(t[key])], separators=(',', ':')).encode()).hexdigest()
                for t in [cases[0], *cases[2:]])
    for t in cases:
        t[key].reverse()
    denied, trained, used = {'denied'}, {'trained'}, {'used'}
    args = cases, denied, trained, used
    before = deepcopy(args)
    assert check(group, *args) == (ids, (False,) * len(ids))
    for j, identity in enumerate(ids):
        with pytest.raises(ValueError):
            check(group, cases, {identity}, trained, used)
        with pytest.raises(ValueError):
            check(group, cases, denied, trained, {identity})
        if group == 'one' or (group == 'variables' and j):
            assert check(group, cases, denied, {identity}, used) == (ids, tuple(i == j for i in range(len(ids))))
        else:
            with pytest.raises(ValueError):
                check(group, cases, denied, {identity}, used)
    assert args == before


def _reject(group, cases):
    with pytest.raises(ValueError):
        check(group, cases, set(), set(), set())


def test_pair_and_split():
    one = _cases('one')
    _reject('one', one * 2)
    _reject('one', [one[0], one[0]])
    _reject('one', [one[0], dict(one[1], start='e1')])
    _reject('one', [one[0], dict(one[1], labels=['l1', 'l0'])])
    _reject('one', [one[0], dict(one[1], edges=one[1]['edges'][::-1])])
    _reject('early', _cases('late'))
    _reject('late', _cases('early'))
    _reject('early', _cases('early')[:2])
    _reject('variables', _cases('late'))
    _reject('unknown', _cases('early'))


@pytest.mark.parametrize('column,value', [(0, 'e7'), (1, 'l2'), (1, 'l8'), (2, 'e0'), (2, 'e8')])
def test_unqueried_branch_still_checked(column, value):
    cases = _cases('late')
    for t in cases:
        t['edges'][-1][column] = value
    _reject('late', cases)


def test_residue():
    cases = _cases('early')
    for t in cases:
        for row in t['edges']:
            if row[1] == 'l4':
                row[1] = 'l5'
    _reject('early', cases)


@pytest.mark.parametrize('row', [['copy', 'e2', 'v2'], ['set', 'e0', 'v2'], ['set', 'e2', 'v1'],
                                 ['set', 'e9', 'v2'], ['set', 'e2', 'v9']])
def test_lookup_grammar(row):
    cases = _cases('variables')
    for t in cases:
        t['instructions'][0] = row
    _reject('variables', cases)


def test_queries_and_edits_must_be_exact_even_when_answers_match():
    a, b, r, i = _cases('variables')
    _reject('variables', [a, dict(b, target='e7'), r, i])
    _reject('variables', [a, b, dict(r, target='e1'), i])
    _reject('variables', [a, b, r, dict(i, extra=True)])
    for value in ('v2', 'v8', 'v1'):
        i['instructions'][2][2] = value
        _reject('variables', [a, b, r, i])
    a, b, r, i = _cases('late')
    _reject('late', [a, b, i, r])
    _reject('late', [a, b, r, dict(i, edges=i['edges'][::-1])])
    _reject('late', [a, b, r, _cases('early')[3]])
    r['edges'][4:] = i['edges'][4:]
    _reject('late', [a, b, r, i])
