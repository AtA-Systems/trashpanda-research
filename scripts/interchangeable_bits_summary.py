"""Report paired replacement deltas; no threshold chosen from observed results."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.interchangeable_bits import identity, read, write
from trashpanda.bench.stats import bootstrap, proportion_estimate


def summarize(raw):
    if raw['schema'] != 'interchangeable-bits.results.v1':
        raise ValueError('Unexpected experiment schema')
    labels = raw['labels']
    n = len(labels)
    if n < 2 or any(type(v) is not int or v not in (0, 1, 2) for v in labels):
        raise ValueError('Invalid labels')
    reference = raw['pairs']['E0/D0']
    ref_correct = [a == b for a, b in zip(reference['predictions'], labels, strict=True)]
    pairs = {}
    for name, row in raw['pairs'].items():
        predictions = row['predictions']
        if len(predictions) != n or any(type(v) is not int or v not in (0, 1, 2) for v in predictions):
            raise ValueError('Invalid predictions')
        correct = [a == b for a, b in zip(predictions, labels, strict=True)]
        delta = [int(a)-int(b) for a, b in zip(correct, ref_correct, strict=True)]
        stat = bootstrap(delta, lambda xs: sum(xs)/len(xs), seed=0, resamples=1000)
        result = dict(accuracy=proportion_estimate(sum(correct), n).to_dict(),
                      accuracy_delta_pp=100*sum(delta)/n,
                      paired_delta=stat.to_dict(),
                      harmful_cases=sum(v < 0 for v in delta), beneficial_cases=sum(v > 0 for v in delta),
                      errors=n-sum(correct), forced_diagnostic=row.get('forced_diagnostic', False),
                      rejected_by_contract=row.get('rejected_by_contract', False))
        if 'parameters' in row:
            for metric in ('parameters', 'dense_forward_flops_per_example', 'latency_batch128_seconds'):
                result[metric] = row[metric]
                result[metric+'_relative_delta'] = row[metric]/reference[metric]-1
        pairs[name] = result
    primary = [f'E{i}/D0' for i in range(1, 5)] + [f'E0/D{i}' for i in range(1, 5)]
    if any(pairs[k]['rejected_by_contract'] for k in primary):
        raise ValueError('A primary replacement was not compatible')
    return dict(schema='interchangeable-bits.summary.v1', plan=raw['plan'], raw_identity=identity(raw),
                examples=n, reference='E0/D0', primary_replacements=primary, pairs=pairs,
                wire_bytes_per_example=raw['wire_bytes_per_example'],
                absolute_accuracy_interval='Wilson 95%; generated held-out noisy instances',
                paired_interval='Pointwise descriptive bootstrap 95%, seed0, 1000 whole-instance resamples; not simultaneous or across-model-population uncertainty',
                caveats=raw['limitations'] + ['Zero observed errors/delta or a degenerate bootstrap interval does not prove zero population risk.',
                                             'No quality threshold or superiority requirement was imposed; measured deltas are the outcomes.'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Refuse to overwrite a prior summary')
    write(args.output, summarize(read(args.raw)))
    print('SUMMARY_COMPLETE', args.output, flush=True)


if __name__ == '__main__':
    main()
