import json
from itertools import product

import pytest

from scripts.d13_stats import summarize

pytestmark = pytest.mark.unit


def matrix(n=1, seeds=(11,)):
    rows = []
    for group in ('one', 'early', 'late', 'variables'):
        for seed, world, template, source, target in product(
                seeds, range(n if group == 'one' else 1), (0, 1),
                ('structured', 'en', 'es'), ('original', 'en', 'es')):
            if template and source == 'structured':
                continue
            rows.append(dict(group=group, seed=seed, world=world, template=template,
                             source=source, target=target, correct=[True] * 4,
                             exhausted=[False] * 4,
                             fidelity=None if target == 'original' else [True] * 4))
    return rows


def path(rows, src, dst, t=0):
    return [r for r in rows if (r['group'], r['template'], r['source'], r['target'])
            == ('one', t, src, dst)]


def test_quartets_exhaustion_and_secondary_only():
    rows = matrix()
    row, = path(rows, 'es', 'en', 1)
    row['exhausted'][1] = True
    row['correct'][2] = False
    result = json.loads(json.dumps(summarize(rows), allow_nan=False))
    assert result['reference_pass'] and result['integration_pass']
    group = result['groups']['one']
    assert len(group['cells']) == 15
    assert 'fidelity' not in group['cells']['t0:structured->original']
    key = 't1:es->en'
    assert {k: v['mean'] for k, v in group['cells'][key].items()} == dict(
        a=1, b=0, relevant_only=0, irrelevant_only=1, accuracy=.5, quartet_accuracy=.5,
        paired=0, relevant=0, irrelevant=1, all_four=0, exhausted=.25, fidelity=.75)
    for kind in ('template_drop', 'cross_penalty', 'reference_loss'):
        assert group[kind][key]['mean'] == 1
        assert group[kind][key]['ci95'] is None


def test_world_intervals_seed_spread_and_matched_contrasts():
    rows = matrix(2, (22, 11))
    same = path(rows, 'en', 'en')
    cross = path(rows, 'en', 'es')
    same[0]['correct'][0] = cross[0]['correct'][0] = False
    cross[1]['correct'][1] = False
    result = summarize(rows[::-1])
    group = result['groups']['one']
    key = 't0:en->es'
    # Each world has one successful seed; there is no between-world variance.
    assert group['cells'][key]['paired'] == dict(mean=.5, ci95=[.5, .5],
                                               by_seed={'11': 1, '22': 0}, seed_spread=1)
    delta = group['cross_penalty'][key]
    assert delta['mean'] == .25
    assert delta['ci95'] == pytest.approx([.25 - .49, .25 + .49])
    assert delta['seed_spread'] == .5


def test_only_composed_paths_gate_semantics_and_edits_do_not_gate():
    rows = matrix()
    for r in rows:
        if (r['source'] == 'structured') != (r['target'] == 'original'):
            r['correct'] = [False] * 4
        r['correct'][2:] = [False, False]
    assert summarize(rows)['integration_pass']


@pytest.mark.parametrize('gate,limit', [('reference', 3), ('loss', 5), ('cross', 2),
                                        ('structured_fidelity', 1), ('text_fidelity', 1)])
def test_inclusive_aggregate_margins(gate, limit):
    rows = matrix(50, (11, 22))
    paths = {'reference': [('structured', 'original')],
             'loss': [('es', 'es'), ('es', 'en')], 'cross': [('es', 'en')],
             'structured_fidelity': [('structured', 'en')], 'text_fidelity': [('en', 'es')]}
    for count in (limit, limit + 1):
        for src, dst in paths[gate]:
            for row in path(rows, src, dst)[:count]:
                if gate.endswith('fidelity'):
                    row['fidelity'] = [False] * 4
                else:
                    row['correct'][1] = False
        result = summarize(rows)
        assert result['reference_pass'] is (gate != 'reference' or count == limit)
        assert result['integration_pass'] is (count == limit)


def test_reject_incomplete_unmatched_duplicate_or_invalid_data():
    rows = matrix(seeds=(11, 22))
    for invalid in ([], rows[1:], rows[15:], rows + rows[:1],
                    [dict(rows[0], template=1)] + rows[1:],
                    [dict(rows[0], correct=[True] * 3)] + rows[1:],
                    [rows[0], dict(rows[1], fidelity=None)] + rows[2:]):
        with pytest.raises(ValueError):
            summarize(invalid)
