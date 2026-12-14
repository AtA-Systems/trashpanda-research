"""Summarize paired reasoning predictions overall and within each named group."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.swaps.summary import _aggregate, _metrics


CASES = 4096
CLASSES = 10
FIELDS = ('accuracy_pct', 'seed_accuracy_pct', 'delta_pp', 'paired_ci_pp',
          'n', 'errors', 'harmful_cases', 'beneficial_cases')


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _check_ids(values, limit, field):
    if not isinstance(values, list) or len(values) != CASES:
        raise ValueError(f'{field} must be a list of {CASES} IDs')
    if any(type(value) is not int or not 0 <= value < limit for value in values):
        raise ValueError(f'{field} IDs must be integers in [0, {limit})')


def _validate(raw):
    if not isinstance(raw, dict) or not all(_named(raw.get(k)) for k in ('study', 'plan', 'reference')):
        raise ValueError('Expected nonempty study, plan and reference strings')
    if type(raw.get('num_classes')) is not int or raw['num_classes'] != CLASSES:
        raise ValueError(f'num_classes must be the integer {CLASSES}')
    groups = raw.get('groups')
    if (not isinstance(groups, list) or not groups or not all(map(_named, groups))
            or 'all' in groups or len(set(groups)) != len(groups)):
        raise ValueError('Expected unique nonempty group names; all is reserved')

    seeds = raw.get('seeds')
    if (not isinstance(seeds, list) or len(seeds) != 3
            or not all(isinstance(run, dict) and type(run.get('seed')) is int for run in seeds)
            or {run['seed'] for run in seeds} != {0, 1, 2}):
        raise ValueError('Expected one run each for integer seeds 0, 1 and 2')
    conditions = None
    for run in seeds:
        _check_ids(run.get('labels'), CLASSES, 'labels')
        _check_ids(run.get('groups'), len(groups), 'groups')
        if len(set(run['groups'])) != len(groups):
            raise ValueError('Every group must be represented in each seed')
        predictions = run.get('predictions')
        if (not isinstance(predictions, dict) or raw['reference'] not in predictions
                or not all(map(_named, predictions))):
            raise ValueError('Expected named predictions including the reference')
        if conditions is not None and conditions != predictions.keys():
            raise ValueError('Conditions must match across seeds')
        conditions = predictions.keys()
        for name, values in predictions.items():
            _check_ids(values, CLASSES, f'predictions[{name}]')


def summarize(raw):
    """Pool counts but weight seeds equally, reporting seed accuracies in ID order.

    The paired 95% bootstrap intervals condition on the three trained systems;
    they measure case uncertainty, not variation across new training runs.
    """
    _validate(raw)
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    runs = sorted(raw['seeds'], key=lambda run: run['seed'])
    reference = raw['reference']
    groups = {'all': None, **{name: i for i, name in enumerate(raw['groups'])}}
    strata = {}
    for group, index in groups.items():
        strata[group] = {}
        for name in runs[0]['predictions']:
            row = _aggregate([_metrics(run, name, reference, index) for run in runs])
            strata[group][name] = {key: row[key] for key in FIELDS}
    return dict(study=raw['study'], plan=raw['plan'], reference=reference,
                raw_identity=hashlib.sha256(encoded).hexdigest(), strata=strata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(json.loads(args.raw.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
