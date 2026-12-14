import hashlib
import json
import sys
from copy import deepcopy

import pytest
import torch

from scripts.reasoning import lookahead_stats as stats


def digest(traces):
    return hashlib.sha256(json.dumps(traces, separators=(',', ':')).encode()).hexdigest()


def put(run, name, traces):
    run['predictions'][name] = [trace[::3] for trace in traces]
    run['trace_hashes'][name] = digest(traces)


@pytest.fixture
def logs(monkeypatch):
    def worlds(seed, split):
        assert split == 'test' and seed in range(3)
        return dict(x=torch.tensor([[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 5, 0],
                                    [31, 30, 30, 31]], device='cpu'),
                    group=torch.tensor([0, 4, 5, 1], device='cpu'))

    monkeypatch.setattr(stats.goal_worlds, 'worlds', worlds)
    clean = ['500', '500', '010020030040050550', '4uv5uv']
    shock = ['500', '020030040540', '500', '4vv1uv5uv']
    run = dict(predictions={}, trace_hashes={})
    parent = {}
    for arm in ('imitation', 'rl', 'hybrid'):
        for suffix, traces in [('', clean), ('_shock', shock)]:
            parent[arm + suffix] = traces.copy()
            for mode in ('reactive', 'one', 'two', 'exact1', 'exact2', 'retry'):
                put(run, f'{arm}/{mode}{suffix}', traces)
    raw = dict(seeds=[dict(seed=s, **deepcopy(run)) for s in (2, 1, 0)])
    parents = dict(seeds=[dict(seed=s, predictions=deepcopy(parent)) for s in range(3)])
    return raw, parents


def test_paired_counts_and_strata(logs):
    raw, parent = logs
    run = raw['seeds'][2]
    put(run, 'rl/two', ['100500', '010020030040540', '100' * 12, '4uv5uv'])
    put(run, 'rl/reactive_shock', ['500', '500', '500', '4vv1uv5uv'])
    parent['seeds'][0]['predictions']['rl_shock'][1] = '500'
    report = stats.summarize(raw, parent)
    assert set(report) == {'all', 'short', 'long', 'swap-required'}
    assert len(report['all']) == 36
    assert [report[g]['rl/two']['n'] for g in ('all', 'short', 'long', 'swap-required')] == [12, 9, 3, 3]
    row = report['all']['rl/two']
    assert row['reference'] == 'rl/reactive'
    assert row['successes'] == 9 and row['optimal_successes'] == 8
    assert row['excess_calls'] == 1 and row['calls'] == 30
    assert row['wrong_finish'] == 2 and row['timeout'] == 1
    assert row['changed_traces'] == 3 and row['delta_pp'] == 0
    assert row['failures_rescued'] == row['regressions'] == 1
    assert report['long']['rl/two']['seed_accuracy_pct'] == [0, 100, 100]
    assert report['short']['rl/two']['delta_pp'] == pytest.approx(100 / 9)
    shock = report['all']['rl/one_shock']
    assert shock['reference'] == 'rl/reactive_shock'
    assert shock['changed_traces'] == shock['failures_rescued'] == 1
    assert shock['regressions'] == 0 and shock['delta_pp'] == pytest.approx(25 / 3)
    assert report['all']['rl/reactive_shock']['changed_traces'] == 0
    assert report['long']['rl/one_shock']['mean_excess_calls'] is None


def test_boundary_shock_and_optional_parent(logs):
    raw, _ = logs
    put(raw['seeds'][0], 'hybrid/retry_shock', ['500', '500', '500', '0uu2uv5uv'])
    row = stats.summarize(raw)['swap-required']['hybrid/retry_shock']
    assert row['changed_traces'] == 1 and row['optimal_successes'] == 3


@pytest.mark.parametrize('actions', ['', '6', '５', None, '05' * 7, '55', '0'])
def test_bad_actions(logs, actions):
    raw, _ = logs
    raw['seeds'][2]['predictions']['imitation/one'][0] = actions
    with pytest.raises(ValueError, match='case 0, imitation/one'):
        stats.summarize(raw)


@pytest.mark.parametrize('change', ['seed', 'condition', 'missing_hash', 'length', 'hash', 'actions'])
def test_tampering(logs, change):
    raw, _ = logs
    run = raw['seeds'][2]
    name = 'hybrid/exact2_shock'
    if change == 'seed':
        run['seed'] = False
    elif change == 'condition':
        del run['predictions'][name]
    elif change == 'missing_hash':
        del run['trace_hashes'][name]
    elif change == 'length':
        run['predictions'][name].pop()
    elif change == 'hash':
        run['trace_hashes'][name] = digest(run['predictions'][name])
    else:
        run['predictions'][name][0] = '05'
    with pytest.raises(ValueError, match='trace hash mismatch' if change in ('hash', 'actions') else None):
        stats.summarize(raw)


def test_parent_checks_full_returned_states_and_rehashed_actions(logs):
    raw, parent = logs
    traces = parent['seeds'][0]['predictions']['hybrid_shock']
    traces[3] = '4uv1uv5uv'  # Same actions, different first return.
    with pytest.raises(ValueError, match='hybrid/reactive_shock: parent trace mismatch'):
        stats.summarize(raw, parent)
    traces[3] = '4vv1uv5uv'
    put(raw['seeds'][2], 'hybrid/reactive_shock', traces[:3] + ['0uu2uv5uv'])
    with pytest.raises(ValueError, match='parent trace mismatch'):
        stats.summarize(raw, parent)


def test_cli(logs, tmp_path, monkeypatch):
    raw, parent = logs
    source, original, output = (tmp_path / f'{name}.json' for name in ('raw', 'parent', 'report'))
    source.write_text(json.dumps(raw))
    original.write_text(json.dumps(parent))
    argv = ['lookahead_stats', '--raw', str(source), '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        stats.main()
    argv.extend(['--parent', str(original)])
    stats.main()
    assert json.loads(output.read_text())['all']['imitation/exact1']['accuracy_pct'] == 75
