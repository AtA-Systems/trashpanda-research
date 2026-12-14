import random

import pytest

from scripts.role_data import GROUPS, sample
from scripts.wire_stats import summarize
from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.tasks import execute


def test_paired_width_contrasts():
    pair = sample(random.Random(42), 'one', test=True)
    correct = [dict(state=[None] * 8, slot=[None] * 8, answer=[execute(task)[0]] * 8)
               for task in pair]
    wrong = [correct[0], correct[0]]  # One correct answer, but not both.
    test = [pair] * (128 * len(GROUPS))
    rest = [wrong] * (len(test) - 128)
    runs = [{
        '256-256': [wrong] * 64 + [correct] * 64 + rest,
        '256-512': [wrong] * len(test),
        '512-256': [correct] * 64 + [wrong] * 64 + rest,
        '512-512': [correct if seed < 2 else wrong] * 64 + [wrong] * 64 + rest,
    } for seed in range(3)]

    result = summarize(test, runs)
    assert set(result) == set(GROUPS)
    cell = result['one']['cells']['512-512']
    assert [s['both'] for s in cell['seeds']] == [0.5, 0.5, 0]
    assert cell['means']['both'] == pytest.approx(1 / 3)
    assert cell['means']['individual'] == pytest.approx(2 / 3)
    expected = {'input': (5 / 6, -0.5), 'output': (-1 / 6, -0.5),
                'interaction': (-1 / 3, 1), 'both': (2 / 3, -1)}
    contrasts = result['one']['contrasts']
    assert contrasts.keys() == expected.keys()
    for key, (first, second) in expected.items():
        estimate = mean_estimate([first] * 64 + [second] * 64)
        assert contrasts[key]['n'] == 128
        assert contrasts[key]['value'] == pytest.approx(estimate.value)
        assert contrasts[key]['se'] == pytest.approx(estimate.se)
        assert contrasts[key]['ci'] == pytest.approx(estimate.ci)
        for group in GROUPS[1:]:
            assert result[group]['contrasts'][key] == mean_estimate([0] * 128).to_dict()
