"""Verify 10D action logs and compare lookahead with matched reactive policies."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reasoning import goal_worlds
from scripts.reasoning.planning_stats import _replay
from scripts.swaps.summary import _aggregate, _metrics

ARMS = ('imitation', 'rl', 'hybrid')
MODES = ('reactive', 'one', 'two', 'exact1', 'exact2', 'retry')
CONDITIONS = tuple(f'{arm}/{mode}{suffix}' for arm in ARMS
                   for suffix in ('', '_shock') for mode in MODES)
ALPHABET = '0123456789abcdefghijklmnopqrstuv'


def _compact(actions, state, shock, case):
    if (not isinstance(actions, str) or not 1 <= len(actions) <= 12
            or any(a not in '012345' for a in actions)):
        raise ValueError(f'{case}: invalid actions')
    x, y, _, _ = state
    events = []
    for step, action in enumerate(actions):
        if action == '0':
            x = min(31, x + 1)
        elif action == '1':
            x = max(0, x - 1)
        elif action == '2':
            y = min(31, y + 1)
        elif action == '3':
            y = max(0, y - 1)
        elif action == '4':
            x, y = y, x
        if shock and step == 0 and action != '5':
            x += 1 if x < 31 else -1
        events.append(action + ALPHABET[x] + ALPHABET[y])
    return ''.join(events)


def _runs(data, source):
    runs = data.get('seeds') if isinstance(data, dict) else None
    if (not isinstance(runs, list) or len(runs) != 3
            or not all(isinstance(r, dict) and type(r.get('seed')) is int for r in runs)
            or {r['seed'] for r in runs} != {0, 1, 2}):
        raise ValueError(f'{source}: expected seeds 0, 1 and 2')
    return {r['seed']: r for r in runs}


def _stratify(run, parent, totals):
    seed = run['seed']
    world = goal_worlds.worlds(seed, 'test')
    states, depths = world['x'].tolist(), world['group'].tolist()
    predictions, hashes = run.get('predictions'), run.get('trace_hashes')
    for field, values in [('predictions', predictions), ('trace_hashes', hashes)]:
        if not isinstance(values, dict) or set(values) != set(CONDITIONS):
            raise ValueError(f'seed {seed}: invalid {field} conditions')
    for name, actions in predictions.items():
        if not isinstance(actions, list) or len(actions) != len(states):
            raise ValueError(f'seed {seed}: invalid prediction count for {name}')
    if parent is not None and not isinstance(parent.get('predictions'), dict):
        raise ValueError(f'seed {seed}: invalid parent predictions')

    strata = defaultdict(lambda: defaultdict(list))
    traces = {name: [] for name in CONDITIONS}
    for i, (state, depth) in enumerate(zip(states, depths, strict=True)):
        x, y, gx, gy = state
        groups = ['all', 'short' if depth <= 4 else 'long']
        if depth < abs(x - gx) + abs(y - gy):
            groups.append('swap-required')
        for name in CONDITIONS:
            case = f'seed {seed}, case {i}, {name}'
            shock = name.endswith('_shock')
            actions = predictions[name][i]
            trace = _compact(actions, state, shock, case)
            traces[name].append(trace)
            counts = _replay(trace, state, depth, shock, case)
            counts['changed_traces'] = actions != predictions[_reference(name)][i]
            for group in groups:
                strata[group][name].append(counts['successes'])
                totals[group][name].update(counts)

    for name, compact in traces.items():
        encoded = json.dumps(compact, separators=(',', ':')).encode()
        if hashlib.sha256(encoded).hexdigest() != hashes[name]:
            raise ValueError(f'seed {seed}, {name}: trace hash mismatch')
        if parent is not None and name == _reference(name):
            key = name.replace('/reactive', '')
            if compact != parent['predictions'].get(key):
                raise ValueError(f'seed {seed}, {name}: parent trace mismatch')
    return strata


def _reference(name):
    arm = name.split('/')[0]
    return arm + ('/reactive_shock' if name.endswith('_shock') else '/reactive')


def _report(name, rows, counts):
    result = _aggregate(rows)
    result.update(counts)
    result.update(reference=_reference(name), failures_rescued=result['beneficial_cases'],
                  regressions=result['harmful_cases'], mean_calls=counts['calls'] / result['n'],
                  mean_excess_calls=(counts['excess_calls'] / counts['successes']
                                     if counts['successes'] else None))
    return result


def summarize(raw, parent=None):
    """Return stratum -> condition -> seed-weighted success metrics and pooled counts.

    Pair against reactive within arm and shock status. changed_traces counts
    episodes differing at any decision, even if their success outcomes agree.
    When provided, parent is the decoded 10C planning/results.json.
    """
    runs = _runs(raw, 'raw')
    parents = _runs(parent, 'parent') if parent is not None else {}
    totals = defaultdict(lambda: defaultdict(Counter))
    rows = defaultdict(lambda: defaultdict(list))
    for seed in sorted(runs):
        strata = _stratify(runs[seed], parents.get(seed), totals)
        for group, predictions in strata.items():
            subset = dict(seed=seed, labels=[True] * len(predictions[CONDITIONS[0]]),
                          predictions=predictions)
            for name in CONDITIONS:
                rows[group][name].append(_metrics(subset, name, _reference(name), None))
    return {group: {name: _report(name, metrics, totals[group][name])
                    for name, metrics in conditions.items()}
            for group, conditions in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    parent = json.loads(args.parent.read_bytes())
    if parent is None:
        raise ValueError('Missing parent results')
    report = summarize(json.loads(args.raw.read_bytes()), parent)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
