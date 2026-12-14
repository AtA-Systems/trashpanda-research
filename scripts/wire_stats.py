"""World-paired contrasts for the input × output width experiment."""
from statistics import mean

from scripts.capacity_stats import score
from scripts.role_data import GROUPS
from trashpanda.bench.stats import mean_estimate


KEYS = ('256-256', '256-512', '512-256', '512-512')


def summarize(test, runs) -> dict:
    if len(test) != 128 * len(GROUPS) or len(runs) != 3 or any(
            set(run) != set(KEYS) or any(len(v) != len(test) for v in run.values())
            for run in runs):
        raise ValueError('Incomplete study')

    out = {}
    for j, group in enumerate(GROUPS):
        indices = range(j * 128, (j + 1) * 128)
        cells, values = {}, {}
        for key in KEYS:
            scores = [[score(test[i], run[key][i]) for i in indices] for run in runs]
            seeds = [{k: mean(row[k] for row in rows) for k in rows[0]} for rows in scores]
            cells[key] = dict(seeds=seeds, means={k: mean(s[k] for s in seeds) for k in seeds[0]})
            values[key] = [mean(row['both'] for row in world) for world in zip(*scores, strict=True)]

        deltas = {'input': [], 'output': [], 'interaction': [], 'both': []}
        for a, b, c, d in zip(*(values[key] for key in KEYS), strict=True):
            deltas['input'].append(((c - a) + (d - b)) / 2)
            deltas['output'].append(((b - a) + (d - c)) / 2)
            deltas['interaction'].append((d - b) - (c - a))
            deltas['both'].append(d - a)
        contrasts = {key: mean_estimate(xs).to_dict() for key, xs in deltas.items()}
        out[group] = dict(cells=cells, contrasts=contrasts)
    return out
