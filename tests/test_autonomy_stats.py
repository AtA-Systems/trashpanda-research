import json

import pytest

from scripts.reasoning import branch_worlds
from scripts.reasoning.autonomy import ADD, CONDITIONS, FINISH, LIMIT, LOOKUP, THINK
from scripts.reasoning.autonomy_stats import summarize


@pytest.fixture
def raw(monkeypatch):
    # Four cases per depth cover both pattern and THINK assignments. Bypass
    # the split cache so the reduced worlds cannot escape this test.
    monkeypatch.setattr(branch_worlds, 'SIZES', dict(train=10, validation=10, test=36))
    monkeypatch.setattr(branch_worlds, '_splits', branch_worlds._splits.__wrapped__)
    runs = []
    for seed in (2, 1, 0):
        world = branch_worlds.worlds(seed, 'test')
        traces = []
        for padded in world['expert'].tolist():
            expert = [e for e in padded if e[0] >= 0]
            # Expert next states are the next decision's left argument.
            traces.append([e + [following[1]] for e, following in zip(expert, expert[1:] + expert[-1:])])
        labels = world['y'].tolist()
        runs.append(dict(seed=seed, labels=labels, groups=world['group'].tolist(), trace=traces,
                         predictions={name: labels.copy() for name in CONDITIONS}))
    return dict(seeds=runs, components=None)


def test_expert_strata_and_decoder(raw):
    run = raw['seeds'][0]
    run['predictions']['adaptive'][0] = (run['labels'][0] + 1) % 10
    run['predictions']['fixed_two'][1] = -1
    report = summarize(raw)
    json.dumps(report, allow_nan=False)
    sizes = {'all': 108, 'short-held': 12, 'short-familiar': 12, 'long': 48, 'long-held': 24,
             'long-other': 24, 'positive': 96, 'think': 42,
             **{f'depth-{d}': 12 for d in range(9)}}
    assert report.keys() == sizes.keys()
    for name, n in sizes.items():
        counts = report[name]['adaptive']
        assert counts['n'] == counts['exact_trace'] == counts['exact_time'] == n
        assert counts['exact_calls'] == counts['calls'] == counts['required_calls']
        assert counts['exact_call_sequences'] == n
    assert report['all']['adaptive']['mean_calls'] == 4
    accuracy = report['all']['accuracy']
    assert accuracy['adaptive']['errors'] == 1
    assert accuracy['direct']['beneficial_cases'] == 1
    assert accuracy['direct']['delta_pp'] == pytest.approx(100 / 108)
    assert accuracy['fixed_two']['harmful_cases'] == 1
    assert accuracy['fixed_two']['beneficial_cases'] == 1
    assert [s['seed'] for s in accuracy['direct']['per_seed']] == [0, 1, 2]


def test_learned_think_and_call_alignment(raw):
    run = raw['seeds'][0]
    traces = run['trace']
    a, b, c, d = [i for i, depth in enumerate(run['groups']) if depth == 1]
    a, b, c, d = sorted((a, b, c, d), key=lambda i: -len(traces[i]))
    think = next(e for e in traces[a] if e[0] == THINK)
    think[3] = (think[3] + 1) % 10
    traces[b] = [e for e in traces[b] if e[0] != THINK]
    traces[c].insert(-1, [ADD, 8, 4, 2])
    traces[d] = [[THINK, 0, -100, 3] for _ in range(LIMIT)]
    run['predictions']['adaptive'][d] = -1
    row = summarize(raw)['depth-1']
    counts = row['adaptive']
    assert counts['exact_trace'] == 8
    assert counts['exact_time'] == 9
    assert counts['premature'] == counts['late'] == counts['timeout'] == 1
    assert counts['extra_calls'] == counts['missing_calls'] == 1
    assert counts['exact_calls'] == 11
    assert counts['exact_call_sequences'] == 10
    assert row['accuracy']['adaptive']['errors'] == 1


def test_wrong_args_and_finish_at_limit(raw):
    run = raw['seeds'][0]
    trace = next(t for t in run['trace'] if any(e[0] == ADD for e in t))
    event = next(e for e in trace if e[0] == ADD)
    event[1] = (event[1] + 1) % 10
    event[2] = (event[2] - 1) % 10
    trace[:0] = [[THINK, 4, -100, 5]] * (LIMIT - len(trace))
    counts = summarize(raw)['all']['adaptive']
    assert counts['late'] == 1 and counts['timeout'] == 0
    assert counts['exact_calls'] == counts['required_calls'] - 1


@pytest.mark.parametrize('act', [ADD, LOOKUP, FINISH])
def test_invalid_dispatch(raw, act):
    event = next(e for t in raw['seeds'][-1]['trace'] for e in t if e[0] == act)
    event[3] = (event[3] + 1) % 10
    with pytest.raises(ValueError, match='ADD|LOOKUP|FINISH'):
        summarize(raw)


@pytest.mark.parametrize('field', ['labels', 'groups', 'unused', 'after_finish', 'padding',
                                   'short_timeout', 'false_timeout', 'missing_timeout', 'over_limit'])
def test_invalid_record(raw, field):
    run = raw['seeds'][-1]
    trace = run['trace'][0]
    if field in ('labels', 'groups'):
        run[field][0] = (run[field][0] + 1) % 9
    elif field == 'unused':
        trace[-1][2] = 0
    elif field == 'after_finish':
        trace.append(trace[-1])
    elif field == 'padding':
        trace.insert(0, [-1] * 4)
    elif field == 'false_timeout':
        run['predictions']['adaptive'][0] = -1
    else:
        length = LIMIT + {'short_timeout': -1, 'missing_timeout': 0, 'over_limit': 1}[field]
        trace[:] = [[THINK, 0, -100, 9]] * length
        if field != 'missing_timeout':
            run['predictions']['adaptive'][0] = -1
    with pytest.raises(ValueError):
        summarize(raw)


def test_perturbed_oracle_rejoins_or_cycles():
    from scripts.reasoning.autonomy_stats import perturbed_oracle
    # ADD(0,1) yields 2 after corruption; row 2 routes to terminal row 1.
    program = [0, 0, 1, ADD, 1, 0, 0, THINK, 4, 1, 2, ADD, 9]
    assert perturbed_oracle(program, []) == (1, False)
    program[-1] = 0
    assert perturbed_oracle(program, []) == (-1, True)
