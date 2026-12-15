"""Offline 13D matrix statistics. Rates and signed losses are fractions, not pp."""
from itertools import chain
from math import sqrt
from statistics import fmean, stdev


GROUPS = ('one', 'early', 'late', 'variables')
LANGUAGES = ('en', 'es')
TARGETS = ('original', *LANGUAGES)
CELLS = tuple((t, src, dst) for t in (0, 1)
              for src in ('structured', *LANGUAGES) if not t or src != 'structured'
              for dst in TARGETS)
REFERENCE = (0, 'structured', 'original')


def _score(row):
    def quartet(key):
        values = row.get(key)
        if not isinstance(values, list) or len(values) != 4 or not all(
                type(v) is bool for v in values):
            raise ValueError(f'Expected four booleans for {key}')
        return values

    exhausted = quartet('exhausted')
    ok = [v and not e for v, e in zip(quartet('correct'), exhausted)]
    a, b, relevant, irrelevant = ok
    scores = dict(a=a, b=b, relevant_only=relevant, irrelevant_only=irrelevant,
                  accuracy=(a + b) / 2, quartet_accuracy=sum(ok) / 4,
                  paired=a and b, relevant=a and relevant, irrelevant=a and irrelevant,
                  all_four=all(ok), exhausted=sum(exhausted) / 4)
    if row['target'] != 'original':
        scores['fidelity'] = sum(v and not e for v, e in zip(quartet('fidelity'), exhausted)) / 4
    elif row.get('fidelity') is not None:
        raise ValueError('Original decoder has no language fidelity')
    return scores


def _index(rows):
    data = {group: {} for group in GROUPS}
    seeds = set()
    for row in rows:
        group, seed, world = row['group'], row['seed'], row['world']
        cell = row['template'], row['source'], row['target']
        if (any(type(i) is not int for i in (seed, world, cell[0]))
                or group not in data or cell not in CELLS):
            raise ValueError('Invalid 13D row identity')
        seeds.add(seed)
        matrix = data[group].setdefault((seed, world), {})
        if cell in matrix:
            raise ValueError(f'Duplicate row: {group}, {seed}, {world}, {cell}')
        matrix[cell] = _score(row)
    return data, sorted(seeds)


def _estimate(values, seeds):
    # Seed rows, matched world columns. A singleton has no estimable sample SD.
    worlds = [fmean(column) for column in zip(*values, strict=True)]
    # Equal-sized seed rows: pool exact quarter increments before rounding once.
    point = fmean(chain.from_iterable(values))
    interval = None
    if len(worlds) > 1:
        margin = 1.96 * stdev(worlds) / sqrt(len(worlds))
        interval = [point - margin, point + margin]
    means = [fmean(row) for row in values]
    return dict(mean=point, ci95=interval, by_seed=dict(zip(map(str, seeds), means)),
                seed_spread=max(means) - min(means))


def reference_summary(rows):
    data, seeds = _index(rows)
    if not seeds:
        raise ValueError('Missing reference seeds')
    estimates = {}
    for group, matrices in data.items():
        worlds = sorted({w for _, w in matrices})
        if not worlds or any(REFERENCE not in matrices.get((s, w), {}) for s in seeds for w in worlds):
            raise ValueError('Incomplete matched matrix for reference')
        estimates[group] = _estimate([[matrices[s,w][REFERENCE]['paired'] for w in worlds]
                                      for s in seeds], seeds)
    return dict(reference_pass=all(v['mean'] >= .97 for v in estimates.values()), reference=estimates)


def summarize(rows):
    """Require all tasks and a complete matched matrix for every observed seed/world.

    Accuracy is individual A/B accuracy; paired requires both. Positive contrasts
    mean degradation. Only primary point estimates gate; integration includes the
    reference prerequisite, but not external gold calibration or identity checks.
    """
    data, seeds = _index(rows)
    groups = {}
    reference_pass = reference_summary([r for r in rows if r['source']=='structured' and r['target']=='original'])['reference_pass']
    integration_pass = True
    for group, matrices in data.items():
        worlds = sorted({world for _, world in matrices})
        if (not worlds or len(matrices) != len(seeds) * len(worlds)
                or any(len(matrix) != len(CELLS) for matrix in matrices.values())):
            raise ValueError(f'Incomplete matched matrix for {group}')

        def estimate(cell, metric, subtract=None):
            def value(matrix):
                x = matrix[cell][metric]
                return x if subtract is None else x - matrix[subtract][metric]

            return _estimate([[value(matrices[s, w]) for w in worlds] for s in seeds], seeds)

        cells, losses, cross, drops = {}, {}, {}, {}
        example = matrices[seeds[0], worlds[0]]
        for cell in CELLS:
            t, src, dst = cell
            key = f't{t}:{src}->{dst}'
            stats = cells[key] = {m: estimate(cell, m) for m in example[cell]}
            if cell != REFERENCE:
                losses[key] = estimate(REFERENCE, 'paired', cell)
            if t == 1:
                drops[key] = estimate((0, src, dst), 'paired', cell)
            elif dst in LANGUAGES:
                integration_pass &= stats['fidelity']['mean'] >= .99
                if src in LANGUAGES:
                    integration_pass &= losses[key]['mean'] <= .05
            if src in LANGUAGES and dst in LANGUAGES and src != dst:
                cross[key] = estimate((t, src, src), 'paired', cell)
                if t == 0:
                    integration_pass &= cross[key]['mean'] <= .02
        groups[group] = dict(n_worlds=len(worlds), cells=cells, reference_loss=losses,
                             cross_penalty=cross, template_drop=drops)
    return dict(seeds=seeds, groups=groups, reference_pass=reference_pass,
                integration_pass=reference_pass and integration_pass)
