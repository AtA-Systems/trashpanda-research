"""Synthetic terminal validation records only; no model or validation examples."""
import numpy as np
import pytest

from scripts import e14_plan as plan
from scripts.e14_variation import extract


ROUTES = ('en-en', 'en-es', 'es-en', 'es-es')
# Winning config, directions correct on A/B, directions correct on all four.
WINNERS = {'S': (1, 2, 1), 'J': (2, 4, 3), 'J0': (1, 4, 4),
           'M': (0, 1, 0), 'M+': (2, 3, 3)}


def _cell(paired, four):
    masks = dict(a=paired, b=paired, relevant=four, irrelevant=paired,
                 paired=paired, all_four=four)
    counts = {name: mask.bit_count() for name, mask in masks.items()}
    return dict(**counts, a_relevant=four.bit_count(), a_irrelevant=paired.bit_count(),
                form=512, exhausted=0,
                bits={name: f'{mask:032x}' for name, mask in masks.items()})


def _records(size):
    records = []
    for trial in plan.jobs(size):
        if trial['arm'] == 'prefix':
            continue
        winner, pairs, fours = WINNERS[trial['arm']]
        if trial['config'] != winner:
            # Config zero ties on paired but loses on all_four for nonzero winners.
            pairs = pairs if trial['config'] == 0 else 0
            fours = 0
        seed = plan.SEEDS.index(trial['seed'])
        cells = {}
        for group, world in [('one', 9), ('early', (0, 63)[seed]),
                             ('late', (64, 127)[seed]), ('variables', 27)]:
            cells[group] = {}
            for i, route in enumerate(ROUTES):
                bit = 1 << world
                cells[group][route] = _cell(bit if i < pairs else 0, bit if i < fours else 0)
        terminal = dict(step=trial['end'], paired=2*pairs, all_four=2*fours, cells=cells)
        records.append(dict(trial=trial, pools='ab'*32, terminal=terminal))
    return records[::-1]  # Encounter order must not determine the seed axis.


@pytest.mark.parametrize('size', [16, 64])
def test_selected_world_contrasts(size):
    records = _records(size)
    terminal = {r['trial']['key']: r['terminal'] for r in records}
    expected_selection = plan.select(size, terminal)
    differences, selection = extract(size, records)
    assert selection == expected_selection
    assert {arm: row['index'] for arm, row in selection.items()} == {
        arm: spec[0] for arm, spec in WINNERS.items()}
    assert isinstance(differences, np.ndarray)
    expected = np.zeros((2, 2, 128, 1, 6))
    # J, M, M+ minus S, each paired then all-four; each direction contributes 25 pp.
    for seed, task, world in [(0, 0, 0), (0, 1, 64), (1, 0, 63), (1, 1, 127)]:
        expected[seed, task, world, 0] = [50, 50, -25, -25, 25, 50]
    np.testing.assert_array_equal(differences, expected)


@pytest.mark.parametrize('damage', [
    'missing', 'duplicate', 'wrong_size', 'recipe', 'step', 'mixed_pools', 'bad_digest',
    'missing_group', 'missing_route', 'missing_mask', 'short_mask', 'non_hex',
    'count', 'intersection', 'paired_mask', 'four_mask', 'paired_total', 'four_total',
])
def test_reject_invalid_evidence(damage):
    records = _records(16)
    # Even a losing J0 row must be checked before selection.
    row = next(r for r in records if r['trial']['arm'] == 'J0' and r['trial']['config'] == 0)
    terminal = row['terminal']
    cell = terminal['cells']['early']['en-en']
    if damage == 'missing':
        records.remove(row)
    elif damage == 'duplicate':
        records[0] = row
    elif damage == 'wrong_size':
        return _reject(64, records)
    elif damage == 'recipe':
        row['trial']['recipe'][0] *= 2
    elif damage == 'step':
        terminal['step'] -= 1
    elif damage == 'mixed_pools':
        row['pools'] = 'cd'*32
    elif damage == 'bad_digest':
        for record in records:
            record['pools'] = 'AB'*32
    elif damage == 'missing_group':
        del terminal['cells']['variables']
    elif damage == 'missing_route':
        del terminal['cells']['one']['es-en']
    elif damage == 'missing_mask':
        del cell['bits']['irrelevant']
    elif damage == 'short_mask':
        cell['bits']['a'] = cell['bits']['a'][1:]
    elif damage == 'non_hex':
        cell['bits']['b'] = 'z'*32
    elif damage == 'count':
        cell['a'] += 1
    elif damage == 'intersection':
        cell['a_irrelevant'] -= 1
    elif damage == 'paired_mask':
        cell['bits']['paired'] = f'{2:032x}'  # Same popcount, wrong world.
    elif damage == 'four_mask':
        cell['bits']['all_four'] = cell['bits']['paired']
        cell['all_four'] = 1
        terminal['all_four'] += 1
    elif damage == 'paired_total':
        terminal['paired'] += 1
    elif damage == 'four_total':
        terminal['all_four'] += 1
    _reject(16, records)


def _reject(size, records):
    with pytest.raises(ValueError):
        extract(size, records)


def test_descriptive_seed_spread_not_inference():
    from scripts.e14_variation import describe
    rows = _records(64)
    for row in rows:
        t = row['trial']
        if t['arm'] == 'J' and t['seed'] == plan.SEEDS[1] and t['config'] in (0, 2):
            terminal = row['terminal']
            terminal['cells']['early']['es-es'] = _cell(0, 0)
            terminal['paired'] -= 1
    report = describe(64, rows)
    assert report['labels'][0] == 'J-S paired'
    a, b = 50/128, 75/256
    assert [r[0] for r in report['seed_differences_pp']] == [a, b]
    assert report['between_seed_sd_pp'][0] == pytest.approx((a-b)/np.sqrt(2))
    assert report['between_seed_sd_pp'][1] == 0
    assert report['conditional_world_se_pp'][1] > 0
    assert 'not confirmation' in report['scope']
    assert not {'decisions', 'intervals', 'competitive'} & report.keys()
