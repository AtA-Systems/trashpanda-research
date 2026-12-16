"""Synthetic 14A sensitivity checks only."""
import json
from math import sqrt

import numpy as np
import pytest

from scripts import e14_plan as plan, e14_precision as precision, e14_variation as variation
from scripts.e14_sensitivity import sensitivity
from test_e14_variation import _cell, _records


def test_measured_spread_and_conservative_projection():
    records = _records(64)
    for record in records:
        trial = record['trial']
        if (trial['arm'], trial['config'], trial['seed']) == ('J', 2, plan.SEEDS[1]):
            row = record['terminal']
            for branch in variation.BRANCHES:
                for route in variation.ROUTES:
                    row['cells'][branch][route] = _cell((1 << 64)-1, 0)
            row.update(paired=512, all_four=0)
    report = sensitivity(records)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    measured = report['measured']
    assert measured == variation.describe(64, records)
    sd = [(50-100/128)/sqrt(2)] + [4]*5
    np.testing.assert_allclose(report['planning_seed_sd_pp'], sd)
    world = np.array(measured['conditional_world_se_pp']) / sqrt(2)
    assert world.min() > 0
    assert [s['seeds'] for s in report['scenarios']] == [5, 10, 20]
    for scenario in report['scenarios']:
        n = scenario['seeds']
        assert scenario['worlds_per_task'] == 256
        expected = precision.t_critical(n-1, 6) * np.sqrt(np.square(sd)/n + world**2)
        np.testing.assert_allclose(scenario['bonf_t_half_width_pp'], expected)
    assert 'no inference' in report['scope']
    assert all(any(term in c for c in report['caveats']) for term in ('small n', 'coverage'))


def test_requires_complete_size_64_grid():
    for records in (_records(16), _records(64)[:-1]):
        with pytest.raises(ValueError):
            sensitivity(records)
