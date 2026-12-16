"""CPU-only checks for the paired 14B/14C schedules (COG-EXP-014 §4)."""
from itertools import product

import pytest

from scripts import e14_plan as plan
from scripts.e14_confirmation import trials
from scripts.e14_forecast import verify


CONFIGS = {'S': 2, 'J': 1, 'J0': 0, 'M': 1, 'M+': 2}


@pytest.mark.parametrize('blocks', [5, 17, 100])
def test_paired_trials_and_unique_keys(blocks):
    keys = {job['key'] for size in (16, 64) for quality in (False, True)
            for job in plan.jobs(size, quality)}
    expected = set(product(range(14000, 14000 + blocks), ('P', 'C'), ('prefix', *CONFIGS)))
    for size in (16, 64):
        rows = trials(size, blocks, CONFIGS.copy())
        assert isinstance(rows, list)
        assert len(rows) == 12 * blocks
        assert {(r['seed'], r['endpoint'], r['arm']) for r in rows} == expected
        for row in rows:
            assert isinstance(row, dict)
            assert row['key'] and row['key'] not in keys
            keys.add(row['key'])
            assert row['size'] == size
            assert row['sampler_seed'] == 100000 + row['seed']
            index = 0 if row['arm'] == 'prefix' else CONFIGS[row['arm']]
            assert row['config'] == index
            assert row['recipe'] == list(plan.GRID[index])


@pytest.mark.parametrize('size', [16, 64])
def test_exposure_and_largest_affordable_four_batch_block(size):
    costs = verify()['blocks']  # FLOPs per four batches of 16 rows
    cap = 2500 * costs['prefix'] + 1250 * costs['J']
    for row in trials(size, 5, dict.fromkeys(CONFIGS, 0)):
        arm, start, end = row['arm'], row['start'], row['end']
        assert row['config'] == 0
        assert row['recipe'] == list(plan.GRID[0])
        assert start < end and start % 4 == end % 4 == 0
        assert start * size == (160000 if arm in ('S', 'J') else 0)
        if arm == 'prefix':
            assert end * size == 160000
        elif row['endpoint'] == 'P':
            assert end * size == 320000
        else:
            block = costs[arm] * (size // 16)
            prefix = costs['prefix'] * (start * size // 64)
            spent = prefix + (end - start) // 4 * block
            assert spent <= cap < spent + block
            assert 100 * spent >= 99 * cap


@pytest.mark.parametrize('size, blocks', [
    (32, 5), (0, 5), ('16', 5), (16.0, 5), (None, 5),
    (16, 4), (64, 101), (16, 5.0), (16, '5'), (16, None),
])
def test_invalid_dimensions(size, blocks):
    with pytest.raises(ValueError):
        trials(size, blocks, CONFIGS.copy())


@pytest.mark.parametrize('configs', [
    None, list(CONFIGS), {}, {k: v for k, v in CONFIGS.items() if k != 'M+'},
    dict(CONFIGS, prefix=0), dict(CONFIGS, unknown=1),
    *(dict(CONFIGS, J=value) for value in (-1, len(plan.GRID), True, 1.0, '1', None)),
])
def test_invalid_configs(configs):
    with pytest.raises(ValueError):
        trials(16, 5, configs)


@pytest.mark.parametrize('size', [16, 64])
def test_budget_marks_and_accounting(size):
    from scripts.e14_confirmation import STAGES, checks, feasibility
    rows = trials(size, 5, CONFIGS)
    with pytest.raises(ValueError):
        checks(rows)
    timing = dict.fromkeys(STAGES, dict(step_seconds=1, eval_seconds=2))
    def gate(remaining, overhead=300):
        return feasibility(size, 5, timing, 10, remaining=remaining, overhead=overhead)
    result = gate(86400)
    for i, phase in enumerate(('P', 'C')):
        group = rows[6*i:6*i+6]
        schedule = checks(group)
        for t in group:
            points, saves = schedule[t['arm']]
            assert set(saves) <= set(points)
            assert t['start'] < min(points) <= max(points) == t['end']
            if t['arm'] == 'prefix':
                continue
            for p in (10, 25, 50, 75, 100):
                target = (t['end'] if phase == 'P' else t['standalone_flops']) * p / 100
                prefix = t['start'] if phase == 'P' else t['standalone_flops'] - t['stage_flops']
                if target <= prefix:
                    unit = prefix / t['start']
                    assert any((n-1)*unit < target <= n*unit for n in schedule['prefix'][1])
                else:
                    unit = 1 if phase == 'P' else t['stage_flops'] / (t['end'] - t['start'])
                    assert any((n-t['start']-1)*unit < target-prefix <= (n-t['start'])*unit for n in saves)
        a = result['phases'][phase]
        assert a['logical_flops'] - a['physical_flops'] == 5 * plan.COST['prefix']
        assert a['physical_updates'] == a['training_seconds']
        assert a['validation_seconds'] == 2 * a['checks']
        assert a['publication_seconds'] == 10 * a['publications']
    assert result['phases']['P']['physical_rows'] == 7200000
    assert result['phases']['P']['logical_rows'] == 8000000
    needed = result['required_seconds']
    assert gate(needed)['time_fits'] and not gate(needed - 1)['time_fits']
    for invalid in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            gate(needed, invalid)
