"""Replay 10B adaptive dispatches and summarize paired test predictions."""
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

from scripts.reasoning import branch_worlds
from scripts.reasoning.autonomy import ADD, CONDITIONS, FINISH, LIMIT, LOOKUP, REFERENCE, THINK
from scripts.swaps.summary import _aggregate, _metrics


def _replay(trace, prediction, table, case):
    if not isinstance(trace, list) or not 1 <= len(trace) <= LIMIT:
        raise ValueError(f'{case}: invalid trace length')
    for step, event in enumerate(trace):
        if (not isinstance(event, list) or len(event) != 4
                or any(type(x) is not int for x in event)):
            raise ValueError(f'{case}: malformed event at step {step}')
        act, left, right, nxt = event
        if (act not in (ADD, LOOKUP, THINK, FINISH) or not 0 <= left < 10
                or not 0 <= nxt < 10 or not (0 <= right < 10 if act == ADD else right == -100)):
            raise ValueError(f'{case}: invalid event at step {step}')
        # Arguments and THINK results are learned, not constrained to the expert path.
        if act == ADD and nxt != (left + right) % 10:
            raise ValueError(f'{case}: ADD result mismatch')
        if act == LOOKUP and nxt != table[left]:
            raise ValueError(f'{case}: LOOKUP result mismatch')
        if act == FINISH and (nxt != left or step != len(trace) - 1):
            raise ValueError(f'{case}: invalid FINISH')
    # FINISH returns a digit to a learned decoder, not necessarily its prediction.
    timeout = trace[-1][0] != FINISH
    if timeout != (prediction == -1) or (timeout and len(trace) != LIMIT):
        raise ValueError(f'{case}: invalid timeout')


def _names(depth, required, think):
    yield 'all'
    yield f'depth-{depth}'
    if depth:
        yield 'positive'
    if think:
        yield 'think'
    if depth >= 3:
        held = 'LLL' in ''.join('L' if op == LOOKUP else 'A' for op, _, _ in required)
        if depth <= 4:
            yield 'short-held' if held else 'short-familiar'
        else:
            yield 'long'
            yield 'long-held' if held else 'long-other'


def _counts(trace, expert, required):
    calls = [event[:3] for event in trace if event[0] in (ADD, LOOKUP)]
    timeout = trace[-1][0] != FINISH
    exact = len(trace) == len(expert) and all(
        event[:3] == target and (target[0] != THINK or event[3] == 9 - target[1])
        for event, target in zip(trace, expert))
    diff = len(calls) - len(required)
    return dict(n=1, exact_trace=exact, exact_time=not timeout and len(trace) == len(expert),
                premature=not timeout and len(trace) < len(expert),
                late=not timeout and len(trace) > len(expert), timeout=timeout,
                calls=len(calls), required_calls=len(required), extra_calls=max(diff, 0),
                missing_calls=max(-diff, 0), extra_call_cases=diff > 0,
                exact_calls=sum(a == b for a, b in zip(calls, required)),
                exact_call_sequences=calls == required)


def perturbed_oracle(instruction, table):
    """Post-hoc check: can the correct local rule reconverge after a wrong return?"""
    state = instruction[0]
    changed = False
    for _ in range(LIMIT):
        a, b, op, right = instruction[1 + 4*state:5 + 4*state]
        if a == b:
            return state, False
        if op == THINK:
            state = 9 - state
            continue
        if op == ADD and right == 0:
            # Not present on simple expert paths. After the first return this is a self-loop.
            if changed:
                return -1, True
        state = (state + right) % 10 if op == ADD else table[state]
        if not changed:
            state = (state + 1) % 10
            changed = True
    return -1, False


def _stratify(run, totals):
    seed = run['seed']
    world = branch_worlds.worlds(seed, 'test')
    n = len(world['y'])
    for field, key in [('labels', 'y'), ('groups', 'group')]:
        values = run.get(field)
        if values != world[key].tolist() or any(type(v) is not int for v in values):
            raise ValueError(f'seed {seed}: invalid {field}')
    predictions = run.get('predictions')
    if not isinstance(predictions, dict) or set(predictions) != set(CONDITIONS):
        raise ValueError(f'seed {seed}: invalid conditions')
    for name, values in predictions.items():
        if (not isinstance(values, list) or len(values) != n
                or any(type(v) is not int or not -1 <= v < 10 for v in values)):
            raise ValueError(f'seed {seed}: invalid predictions for {name}')
    traces = run.get('trace')
    if not isinstance(traces, list) or len(traces) != n:
        raise ValueError(f'seed {seed}: expected {n} traces')

    instructions = world['instruction'].tolist()
    indices = defaultdict(list)
    for i, (trace, table, padded) in enumerate(zip(traces, world['table'].tolist(), world['expert'].tolist())):
        _replay(trace, predictions[REFERENCE][i], table, f'seed {seed}, case {i}')
        expert = [event for event in padded if event[0] != -1]
        required = [event for event in expert if event[0] in (ADD, LOOKUP)]
        counts = _counts(trace, expert, required)
        perturbed, zero_add = perturbed_oracle(instructions[i], table)
        mismatch = predictions['corrupt_first'][i] != perturbed
        counts.update(perturbed_oracle_correct=perturbed == run['labels'][i],
                      perturbed_oracle_timeouts=perturbed == -1, perturbed_mismatches=mismatch,
                      perturbed_zero_add=zero_add, perturbed_zero_add_mismatches=mismatch and zero_add)
        for name in _names(run['groups'][i], required, any(e[0] == THINK for e in expert)):
            indices[name].append(i)
            totals[name].update(counts)
    return indices


def summarize(raw):
    """Return stratum -> accuracy (equal seed weights) and adaptive (pooled counts).

    Timing compares decision counts including THINK and FINISH; timeouts are
    disjoint from late finishes. Exact calls count matches by external ordinal.
    """
    runs = raw.get('seeds') if isinstance(raw, dict) else None
    if (not isinstance(runs, list) or len(runs) != 3
            or not all(isinstance(r, dict) and type(r.get('seed')) is int for r in runs)
            or {r['seed'] for r in runs} != {0, 1, 2}):
        raise ValueError('Expected seeds 0, 1 and 2')
    totals = defaultdict(Counter)
    rows = defaultdict(lambda: defaultdict(list))
    for run in sorted(runs, key=lambda r: r['seed']):
        for name, indices in _stratify(run, totals).items():
            subset = dict(seed=run['seed'], labels=[run['labels'][i] for i in indices],
                          predictions={k: [values[i] for i in indices]
                                       for k, values in run['predictions'].items()})
            for condition in CONDITIONS:
                rows[name][condition].append(_metrics(subset, condition, REFERENCE, None))
    return {name: dict(accuracy={k: _aggregate(v) for k, v in rows[name].items()},
                       adaptive={**{k: v for k, v in counts.items() if not k.startswith('perturbed_')},
                                 'mean_calls': counts['calls'] / counts['n']},
                       posthoc={k: v for k, v in counts.items() if k.startswith('perturbed_')})
            for name, counts in totals.items()}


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
