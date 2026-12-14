"""Summarize paired swap predictions, giving each training seed equal weight."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXAMPLES = 4096
DRAWS = 4000


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _vector(values, field, classes):
    if not isinstance(values, list) or len(values) != EXAMPLES:
        raise ValueError(f'{field} must contain {EXAMPLES} entries')
    if any(type(v) is not int or not 0 <= v < classes
           for v in values):
        raise ValueError(f'Invalid class in {field}')


def _validate(raw):
    if not isinstance(raw, dict) or not all(_name(raw.get(k)) for k in ('study', 'plan', 'reference')):
        raise ValueError('Expected nonempty study, plan and reference strings')
    seeds = raw.get('seeds')
    if not isinstance(seeds, list) or len(seeds) != 3:
        raise ValueError('Expected three training seeds')
    ids = set()
    # Use the task vocabulary even when some classes are absent in a split.
    classes = raw.get('num_classes', 9 if raw['study'] == 'composition' else 3)
    if type(classes) is not int or classes < 3:
        raise ValueError('Invalid num_classes')
    names = grouped = None
    for run in seeds:
        if not isinstance(run, dict) or type(run.get('seed')) is not int or run['seed'] in ids:
            raise ValueError('Expected distinct integer seed IDs')
        ids.add(run['seed'])
        _vector(run.get('labels'), 'labels', classes)
        if 'groups' not in run or (grouped is not None and grouped != (run['groups'] is not None)):
            raise ValueError('Provide groups for every seed or null for every seed')
        grouped = run['groups'] is not None
        if grouped:
            _vector(run['groups'], 'groups', 2)
            if len(set(run['groups'])) != 2:
                raise ValueError('Both strata must be populated in each seed')
        pairs = run.get('predictions')
        if not isinstance(pairs, dict) or raw['reference'] not in pairs or not all(map(_name, pairs)):
            raise ValueError('Expected named predictions including the reference')
        if names is not None and names != pairs.keys():
            raise ValueError('Prediction names differ across seeds')
        names = pairs.keys()
        for name, values in pairs.items():
            _vector(values, f'predictions[{name}]', classes)
    return names, {'seen': 0, 'unseen': 1} if grouped else {'all': None}


def _metrics(run, name, reference, group):
    labels = np.asarray(run['labels'])
    mask = slice(None) if group is None else np.asarray(run['groups']) == group
    correct = (np.asarray(run['predictions'][name]) == labels)[mask]
    baseline = (np.asarray(run['predictions'][reference]) == labels)[mask]
    n = len(correct)
    harmful = int(np.count_nonzero(baseline & ~correct))
    beneficial = int(np.count_nonzero(correct & ~baseline))
    hits = int(np.count_nonzero(correct))
    return dict(seed=run['seed'], n=n, harmful_cases=harmful, beneficial_cases=beneficial,
                errors=n-hits, accuracy_pct=100*hits/n, delta_pp=100*(beneficial-harmful)/n)


def _interval(rows):
    rng = np.random.default_rng(0)
    draws = np.zeros(DRAWS)
    for row in rows:
        n, h, b = row['n'], row['harmful_cases'], row['beneficial_cases']
        # Resampling paired correctness differences needs only their histogram.
        harmful, beneficial, _ = rng.multinomial(n, [h/n, b/n, (n-h-b)/n], size=DRAWS).T
        draws += 100 * (beneficial - harmful) / n
    return np.quantile(draws / len(rows), [0.025, 0.975]).tolist()


def _aggregate(rows):
    result = {key: sum(r[key] for r in rows) for key in ('n', 'errors', 'harmful_cases', 'beneficial_cases')}
    for key in ('accuracy_pct', 'delta_pp'):
        values = [r[key] for r in rows]
        result[key] = sum(values) / len(values)
        result[f'seed_{key}'] = values
        result[f'seed_{key}_range'] = [min(values), max(values)]
    return dict(result, per_seed=rows, paired_ci_pp=_interval(rows))


def summarize(raw):
    """Return JSON-native seed means, pooled counts and conditional delta intervals."""
    names, groups = _validate(raw)
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    strata = {}
    for stratum, group in groups.items():
        strata[stratum] = {
            name: _aggregate([_metrics(run, name, raw['reference'], group) for run in raw['seeds']])
            for name in names
        }
    return dict(study=raw['study'], plan=raw['plan'], reference=raw['reference'],
                raw_identity=hashlib.sha256(encoded).hexdigest(), strata=strata,
                paired_interval=f'Pointwise 95% percentile bootstrap of accuracy delta vs reference (pp); '
                                f'{DRAWS} draws, RNG seed 0. Resample paired examples within each seed '
                                'and stratum, then average seeds equally. Counts are pooled totals.',
                caveats=['Conditional on the trained systems; not simultaneous intervals or inference '
                         'across training seeds or model families. Seed ranges are descriptive.',
                         'A degenerate interval does not establish zero population risk.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.raw.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
