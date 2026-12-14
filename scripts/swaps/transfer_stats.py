"""Summarize Experiment 6 transfer predictions with paired meaning-level intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONDITIONS = ('self', 'raw', 'k8', 'k16', 'k24', 'k32', 'full', 'shuffled', 'ols16')
DIRECTIONS = ('AB', 'BA')
KEYS = tuple(f'{direction}/{condition}' for direction in DIRECTIONS for condition in CONDITIONS)
MEANINGS = 32
NOISES = 128
DRAWS = 4000


def _vector(values, field):
    if not isinstance(values, list) or len(values) != MEANINGS * NOISES:
        raise ValueError(f'{field} must contain {MEANINGS * NOISES} entries')
    if any(type(v) is not int or not 0 <= v < 64 for v in values):
        raise ValueError(f'{field} must contain integer meaning IDs in 0..63')
    return np.asarray(values)


def _scores(raw):
    if not isinstance(raw, dict) or raw.get('study') != 'transfer':
        raise ValueError('Expected study transfer')
    if not isinstance(raw.get('plan'), str) or not raw['plan'].strip():
        raise ValueError('Expected a nonempty plan string')
    seeds = raw.get('seeds')
    if (not isinstance(seeds, list) or len(seeds) != 3
            or any(not isinstance(s, dict) or type(s.get('seed')) is not int for s in seeds)
            or {s['seed'] for s in seeds} != {0, 1, 2}):
        raise ValueError('Expected training seeds 0, 1 and 2 exactly once')

    ids = [None] * len(seeds)
    scores = {key: np.empty((len(seeds), MEANINGS)) for key in KEYS}
    for run in seeds:
        seed = run['seed']
        labels = _vector(run.get('labels'), 'labels')
        meanings, groups, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if len(meanings) != MEANINGS or np.any(counts != NOISES):
            raise ValueError('Expected 32 held-out meanings with 128 examples each')
        ids[seed] = meanings.tolist()
        predictions = run.get('predictions')
        if not isinstance(predictions, dict) or predictions.keys() != set(KEYS):
            raise ValueError('Expected exactly the transfer conditions for both AB and BA')
        for key in KEYS:
            correct = _vector(predictions[key], key) == labels
            scores[key][seed] = 100 * np.bincount(groups, weights=correct) / counts
    return ids, scores


def _row(scores, baseline, ids, draws):
    delta = scores - baseline
    # A draw selects whole meaning clusters independently within each fixed seed.
    sampled = delta[np.arange(len(ids))[:, None, None], draws].mean(axis=(0, 2))
    return dict(accuracy_pct=float(scores.mean()), seed_accuracy_pct=scores.mean(axis=1).tolist(),
                delta_pp=float(delta.mean()), paired_ci_pp=np.quantile(sampled, [.025, .975]).tolist(),
                seed_meanings_above_50=(scores > 50).sum(axis=1).tolist(),
                seed_meaning_accuracy_pct=[{str(i): float(p) for i, p in zip(keys, values)}
                                           for keys, values in zip(ids, scores)])


def summarize(raw):
    """Return JSON-native metrics; all seed lists are indexed by training seed ID."""
    ids, scores = _scores(raw)
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    draws = np.random.default_rng(0).integers(MEANINGS, size=(len(ids), DRAWS, MEANINGS))
    # Average directions before resampling so both use the same meanings and noises.
    for condition in CONDITIONS:
        scores[f'both/{condition}'] = (scores[f'AB/{condition}'] + scores[f'BA/{condition}']) / 2
    rows = {key: _row(values, scores[key.split('/')[0] + '/raw'], ids, draws)
            for key, values in scores.items()}
    return dict(plan=raw['plan'], study=raw['study'], raw_identity=hashlib.sha256(encoded).hexdigest(),
                rows=rows, paired_interval=f'Descriptive 95% percentile intervals for delta vs raw (pp); '
                f'{DRAWS} paired bootstrap draws, RNG seed 0. Resample whole meanings within each seed, '
                'keeping all noises and directions paired. Equal seed and direction weights. Conditional '
                'on these trained systems, not inference across training seeds.')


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
