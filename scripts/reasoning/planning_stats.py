"""Replay 10C goal traces and compare policies within each intervention arm."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reasoning import goal_worlds
from scripts.swaps.summary import _aggregate, _metrics

POLICIES = ('imitation', 'rl', 'hybrid', 'oracle', 'greedy')
CONDITIONS = POLICIES + tuple(p + '_shock' for p in POLICIES)


def _distance(x, y, gx, gy):
    return min(abs(x - gx) + abs(y - gy), 1 + abs(y - gx) + abs(x - gy))


def _replay(trace, state, depth, shock, case):
    if isinstance(trace, str):
        alphabet = '0123456789abcdefghijklmnopqrstuv'
        if not 3 <= len(trace) <= 36 or len(trace) % 3 or any(c not in alphabet for c in trace):
            raise ValueError(f'{case}: invalid compact trace')
        trace = [[alphabet.index(c) for c in trace[i:i+3]] for i in range(0, len(trace), 3)]
    if not isinstance(trace, list) or not 1 <= len(trace) <= 12:
        raise ValueError(f'{case}: invalid trace length')
    x, y, gx, gy = state
    optimum = depth
    finished = False
    for step, event in enumerate(trace):
        if (not isinstance(event, list) or len(event) != 3
                or any(type(v) is not int for v in event)):
            raise ValueError(f'{case}: malformed event at step {step}')
        action, nx, ny = event
        if action == 0:
            x = min(31, x + 1)
        elif action == 1:
            x = max(0, x - 1)
        elif action == 2:
            y = min(31, y + 1)
        elif action == 3:
            y = max(0, y - 1)
        elif action == 4:
            x, y = y, x
        elif action == 5:
            if step != len(trace) - 1:
                raise ValueError(f'{case}: events after FINISH')
            finished = True
        else:
            raise ValueError(f'{case}: invalid action at step {step}')
        if shock and step == 0 and not finished:
            x += 1 if x < 31 else -1
            if depth:
                optimum = 1 + _distance(x, y, gx, gy)
        if (x, y) != (nx, ny):
            raise ValueError(f'{case}: state mismatch at step {step}')
    if not finished and len(trace) != 12:
        raise ValueError(f'{case}: truncated timeout')
    calls = len(trace) - finished
    success = finished and (x, y) == (gx, gy)
    return dict(successes=success, wrong_finish=finished and not success,
                premature=finished and calls < optimum, timeout=not finished, calls=calls,
                optimal_successes=success and calls == optimum,
                excess_calls=calls - optimum if success else 0)


def _stratify(run, totals):
    seed = run['seed']
    world = goal_worlds.worlds(seed, 'test')
    states = world['x'].tolist()
    groups = run.get('groups')
    if (groups != world['group'].tolist() or len(groups) != len(states)
            or any(type(d) is not int for d in groups)):
        raise ValueError(f'seed {seed}: invalid groups')
    predictions = run.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != set(CONDITIONS):
        raise ValueError(f'seed {seed}: invalid conditions')
    for name, traces in predictions.items():
        if not isinstance(traces, list) or len(traces) != len(states):
            raise ValueError(f'seed {seed}: invalid predictions for {name}')

    strata = defaultdict(lambda: defaultdict(list))
    for i, (state, depth) in enumerate(zip(states, groups)):
        x, y, gx, gy = state
        if depth != _distance(*state):
            raise ValueError(f'seed {seed}, case {i}: inconsistent distance')
        names = ['all', f'depth-{depth}', 'short' if depth <= 4 else 'long']
        if depth:
            names.append('positive')
        if depth < abs(x - gx) + abs(y - gy):
            names.append('swap-required')
        for policy in POLICIES:
            clean_success = False
            for name in (policy, policy + '_shock'):
                shock = name != policy
                counts = _replay(predictions[name][i], state, depth, shock,
                                 f'seed {seed}, case {i}, {name}')
                if not shock:
                    clean_success = counts['successes']
                else:
                    delivered = counts['calls'] > 0
                    eligible = depth > 0 and clean_success and delivered
                    counts.update(shock_delivered=delivered, recovery_eligible=eligible,
                                  recovered=eligible and counts['successes'])
                for stratum in names:
                    strata[stratum][name].append(counts['successes'])
                    totals[stratum][name].update(counts)
    return strata


def _report(rows, counts):
    result = _aggregate(rows)
    result.update(counts)
    result['mean_calls'] = counts['calls'] / result['n']
    hits = counts['successes']
    result['mean_excess_calls'] = counts['excess_calls'] / hits if hits else None
    if 'recovery_eligible' in counts:
        eligible = counts['recovery_eligible']
        result['recovery_pct'] = 100 * counts['recovered'] / eligible if eligible else None
    return result


def summarize(raw):
    """Return stratum -> condition -> paired success metrics and pooled counts.

    Accuracy is FINISH-at-goal success, averaged equally across seeds. Calls
    exclude FINISH. Premature finishes are the subset of wrong finishes before
    the optimal call count. Shock recovery is conditional on a clean success,
    positive initial depth and an actual perturbation for that policy.
    """
    runs = raw.get('seeds') if isinstance(raw, dict) else None
    if (not isinstance(runs, list) or len(runs) != 3
            or not all(isinstance(r, dict) and type(r.get('seed')) is int for r in runs)
            or {r['seed'] for r in runs} != {0, 1, 2}):
        raise ValueError('Expected seeds 0, 1 and 2')
    totals = defaultdict(lambda: defaultdict(Counter))
    rows = defaultdict(lambda: defaultdict(list))
    for run in sorted(runs, key=lambda r: r['seed']):
        for stratum, predictions in _stratify(run, totals).items():
            subset = dict(seed=run['seed'], labels=[True] * len(predictions['imitation']),
                          predictions=predictions)
            for name in CONDITIONS:
                reference = 'imitation_shock' if name.endswith('_shock') else 'imitation'
                rows[stratum][name].append(_metrics(subset, name, reference, None))
    return {s: {name: _report(metrics, totals[s][name]) for name, metrics in conditions.items()}
            for s, conditions in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(json.loads(args.raw.read_bytes()))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
