"""Descriptive 14A validation variation only; never read model weights or examples."""
import argparse
import json
import re

import numpy as np

from scripts import e14_plan as plan, e14_precision as precision

BRANCHES = ('early', 'late')
GROUPS = ('one', *BRANCHES, 'variables')
ROUTES = ('en-en', 'en-es', 'es-en', 'es-es')
METRICS = precision.METRICS
WORLDS = 128


def _count(row, key, expected):
    if type(row.get(key)) is not int or row[key] != expected:
        raise ValueError(f'Invalid {key} count')


def _cell(cell):
    bits = cell['bits']
    if (set(bits) != {'a', 'b', 'relevant', 'irrelevant', *METRICS}
            or not all(re.fullmatch(r'[0-9a-f]{32}', v) for v in bits.values())):
        raise ValueError('Expected complete 128-world masks')
    masks = {key: int(v, 16) for key, v in bits.items()}
    if (masks['paired'] != masks['a'] & masks['b'] or
            masks['all_four'] != masks['paired'] & masks['relevant'] & masks['irrelevant']):
        raise ValueError('Inconsistent joint masks')
    for key, mask in masks.items():
        _count(cell, key, mask.bit_count())
    for edit in ('relevant', 'irrelevant'):
        _count(cell, 'a_' + edit, (masks['a'] & masks[edit]).bit_count())
    hits = sum(cell[k] for k in ('a', 'b', 'relevant', 'irrelevant'))
    if (any(type(cell[k]) is not int or cell[k] < 0 for k in ('form', 'exhausted'))
            or max(hits, cell['form']) + cell['exhausted'] > WORLDS * 4):
        raise ValueError('Invalid generation counts')
    return np.unpackbits(np.array([list(masks[m].to_bytes(WORLDS // 8, 'little'))
                                   for m in METRICS], dtype=np.uint8), axis=1, bitorder='little').T


def _panel(row):
    cells = row['cells']
    if set(cells) != set(GROUPS) or any(set(cells[g]) != set(ROUTES) for g in GROUPS):
        raise ValueError('Missing or extra validation task or direction')
    scores = {g: np.stack([_cell(cells[g][r]) for r in ROUTES]) for g in GROUPS}
    branch = np.stack([scores[g] for g in BRANCHES])
    for i, metric in enumerate(METRICS):
        _count(row, metric, int(branch[..., i].sum()))
    return branch.mean(axis=1) * 100


def extract(size, records):
    """Return matched percentage-point differences and the frozen validation selection."""
    if type(size) is not int or size not in (16, 64) or not isinstance(records, list):
        raise ValueError('Expected screened batch size and terminal record list')
    pending = {t['key']: t for t in plan.jobs(size) if t['arm'] != 'prefix'}
    terminal, panels = {}, {}
    try:
        if len(records) != len(pending):
            raise ValueError('Require the complete tuning grid')
        pools = records[0]['pools']
        if not re.fullmatch(r'[0-9a-f]{64}', pools):
            raise ValueError('Invalid pool digest')
        for record in records:
            trial, row = record['trial'], record['terminal']
            key = trial['key']
            expected = pending.pop(key)
            if (record['pools'] != pools or
                    json.dumps(trial, sort_keys=True) != json.dumps(expected, sort_keys=True)):
                raise ValueError('Mixed pools or noncanonical trial')
            _count(row, 'step', expected['end'])
            panels[key] = _panel(row)
            terminal[key] = row
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed or duplicate terminal record') from exc
    selection = plan.select(size, terminal)
    blocks = []
    for seed in plan.SEEDS:
        chosen = {a: panels[plan.job(size, seed, selection[a]['index'], a)['key']] for a in plan.ARMS}
        # Preserve the comparator and metric order of the synthetic sensitivity study.
        blocks.append(np.concatenate([chosen[a] - chosen['S'] for a in precision.COMPARATORS],
                                     axis=-1))
    return np.stack(blocks)[..., None, :], selection


def describe(size, records):
    x, selection = extract(size, records)
    blocks, world_se, _ = precision.components(x)
    return dict(scope='Selected validation only; two tuning seeds, not confirmation',
                size=size, pools=records[0]['pools'], selection=selection,
                labels=precision.LABELS, seeds=list(plan.SEEDS), worlds_per_task=WORLDS,
                seed_differences_pp=blocks[:, 0].tolist(),
                mean_pp=blocks[:, 0].mean(axis=0).tolist(),
                between_seed_sd_pp=blocks[:, 0].std(axis=0, ddof=1).tolist(),
                conditional_world_se_pp=world_se[0].tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', type=int, choices=(16, 64))
    parser.add_argument('records', type=argparse.FileType('r'))
    args = parser.parse_args()
    print(json.dumps(describe(args.size, json.load(args.records)), indent=2, allow_nan=False))
