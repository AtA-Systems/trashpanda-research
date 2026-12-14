import json
import sys
from copy import deepcopy

import pytest
import torch

from scripts.reasoning import planning_stats as stats


@pytest.fixture
def raw(monkeypatch):
    states = [[0, 0, d, 0] for d in range(9)] + [[31, 30, 30, 31]]
    # Use a strict swap advantage (direct cost 2 vs swap cost 1).
    groups = list(range(9)) + [1]

    def worlds(seed, split):
        assert split == 'test' and seed in range(3)
        return dict(x=torch.tensor(states, device='cpu'), group=torch.tensor(groups, device='cpu'))

    monkeypatch.setattr(stats.goal_worlds, 'worlds', worlds)
    clean = [[[0, x, 0] for x in range(1, d + 1)] + [[5, d, 0]] for d in range(9)]
    clean.append([[4, 30, 31], [5, 30, 31]])
    shock = [[[5, 0, 0]], [[0, 2, 0], [1, 1, 0], [5, 1, 0]]]
    shock.extend([[0, x, 0] for x in range(2, d + 1)] + [[5, d, 0]] for d in range(2, 9))
    shock.append([[4, 31, 31], [1, 30, 31], [5, 30, 31]])
    predictions = {p + suffix: deepcopy(traces) for p in ('imitation', 'rl', 'hybrid', 'oracle', 'greedy')
                   for suffix, traces in [('', clean), ('_shock', shock)]}
    return dict(seeds=[dict(seed=s, groups=groups.copy(), predictions=deepcopy(predictions))
                       for s in (2, 1, 0)])


def test_strata_and_paired_success(raw):
    p = raw['seeds'][2]['predictions']
    p['imitation'][5] = [[5, 0, 0]]
    p['rl'][6] = [[0, x, 0] for x in range(1, 7)] + [[3, 6, 0]] * 6
    p['rl'][7].insert(0, [1, 0, 0])
    report = stats.summarize(raw)
    assert set(report) == {'all', 'positive', 'short', 'long', 'swap-required',
                           *(f'depth-{d}' for d in range(9))}
    assert [report[s]['oracle']['n'] for s in ('all', 'positive', 'short', 'long', 'swap-required')] == [30, 27, 18, 12, 3]
    baseline = report['long']['imitation']
    assert baseline['premature'] == baseline['wrong_finish'] == 1
    rl = report['long']['rl']
    assert rl['seed_accuracy_pct'] == [75, 100, 100]
    assert rl['accuracy_pct'] == pytest.approx(100 * 11 / 12)
    assert rl['delta_pp'] == 0 and rl['harmful_cases'] == rl['beneficial_cases'] == 1
    assert rl['timeout'] == 1 and rl['wrong_finish'] == 0
    assert rl['optimal_successes'] == 10 and rl['excess_calls'] == 1
    assert rl['mean_excess_calls'] == 1 / 11
    assert rl['mean_calls'] == (3 * 26 + 6 + 1) / 12
    assert report['depth-5']['rl']['paired_ci_pp'] == pytest.approx([100 / 3] * 2)


def test_intervention_baseline_and_recovery(raw):
    for row in raw['seeds']:
        p = row['predictions']
        p['rl'][1] = [[5, 0, 0]]  # shock success but no clean success
        p['rl_shock'][2] = [[5, 0, 0]]  # not delivered
        p['rl_shock'][3] = [[0, 2, 0], [5, 2, 0]]  # failed recovery
        p['imitation_shock'][4] = [[5, 0, 0]]
        p['rl_shock'][0] = [[1, 1, 0], [1, 0, 0], [5, 0, 0]]
    report = stats.summarize(raw)
    assert report['all']['oracle_shock']['optimal_successes'] == 30
    assert report['depth-0']['rl_shock']['recovery_pct'] is None
    assert report['depth-2']['rl_shock']['mean_excess_calls'] is None
    assert report['depth-4']['rl_shock']['delta_pp'] == 100
    rl = report['all']['rl_shock']
    assert rl['shock_delivered'] == 27
    assert rl['recovery_eligible'] == 21 and rl['recovered'] == 18
    assert rl['recovery_pct'] == pytest.approx(600 / 7)
    assert rl['optimal_successes'] == 21 and rl['excess_calls'] == 6


def test_compact_trace(raw):
    row = raw['seeds'][0]['predictions']
    row['oracle'][-1] = '4uv5uv'
    row['oracle_shock'][-1] = '4vv1uv5uv'
    report = stats.summarize(raw)['swap-required']
    assert report['oracle']['optimal_successes'] == report['oracle_shock']['recovered'] == 3


@pytest.mark.parametrize('trace', ['', '50', '5000', '100' * 13, '5w0', '5V0', 'v00'])
def test_invalid_compact_trace(trace):
    with pytest.raises(ValueError, match='compact case'):
        stats._replay(trace, [0, 0, 0, 0], 0, False, 'compact case')


def test_shock_after_clamp_and_finish_at_limit():
    trace = [[0, 30, 31]] + [[2, 30, 31]] * 10 + [[5, 30, 31]]
    counts = stats._replay(trace, [31, 31, 30, 31], 1, True, 'boundary')
    assert counts['successes'] and counts['excess_calls'] == 10


@pytest.mark.parametrize('trace', [[], [[5, 0, 0]] * 2, [[0, 1, 0]], [[1, 0, 0]] * 13,
                                   [[6, 0, 0]], [[5, 1, 0]], [[5, False, 0]], [[5, 0]],
                                   [[0, 1, 0], [5, 1, 0]], [[0, 2, 0], [0, 4, 0], [5, 4, 0]]])
def test_reject_bad_shock_trace(raw, trace):
    raw['seeds'][2]['predictions']['greedy_shock'][1] = trace
    with pytest.raises(ValueError, match='greedy_shock'):
        stats.summarize(raw)


@pytest.mark.parametrize('field', ['seed', 'groups', 'conditions', 'length'])
def test_reject_bad_row(raw, field):
    row = raw['seeds'][0]
    if field == 'seed':
        row['seed'] = 0
    elif field == 'groups':
        row['groups'][1] = 2
    elif field == 'conditions':
        del row['predictions']['rl']
    else:
        row['predictions']['oracle'].pop()
    with pytest.raises(ValueError):
        stats.summarize(raw)


def test_cli(raw, tmp_path, monkeypatch):
    source, output = tmp_path / 'raw.json', tmp_path / 'report.json'
    source.write_text(json.dumps(raw))
    monkeypatch.setattr(sys, 'argv', ['planning_stats', '--raw', str(source), '--output', str(output)])
    stats.main()
    assert json.loads(output.read_text())['all']['oracle']['accuracy_pct'] == 100
