"""Paired summaries, conditional on the three fixed M1 checkpoints."""
from collections import Counter, defaultdict
from statistics import mean

from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.interfaces import LANGUAGES
from trashpanda.cognition.tasks import check_answer, render_answer
from .controls import PATHS
from .worlds import cell


def summarize(rows, runs):
    pairs = defaultdict(dict)
    if not rows or len({r['split'] for r in rows}) != 1 or [r['seed'] for r in runs] != [0, 1, 2]:
        raise ValueError('Expected one split and three ordered seeds')
    for i, row in enumerate(rows):
        pair = pairs[row['world']]
        if row['template'] in pair:
            raise ValueError('Duplicate world/template')
        pair[row['template']] = i
    for pair in pairs.values():
        if set(pair) != {0, 1} or any(rows[pair[0]][k] != rows[pair[1]][k]
                                       for k in ('task', 'operation', 'depth', 'answer', 'fields')):
            raise ValueError('Incomplete or inconsistent template pair')

    cells = defaultdict(Counter)
    differences = defaultdict(list)
    for run in runs:
        for row, prediction in zip(rows, run['predictions'], strict=True):
            if (prediction['world'], prediction['template']) != (row['world'], row['template']):
                raise ValueError('Misaligned prediction')
            donor = prediction['donor']
            if (donor not in pairs or donor == row['world'] or
                    cell(rows[pairs[donor][row['template']]]) != cell(row)):
                raise ValueError('Invalid shuffle donor')
            paths = prediction['paths']
            if set(paths) != set(PATHS):
                raise ValueError('Missing or extra intervention')
            scores = {}
            for path, outputs in paths.items():
                errors = outputs['mask_errors']
                if type(errors) is not int or not 0 <= errors <= 32:
                    raise ValueError('Invalid mask disagreement count')
                for lang in LANGUAGES:
                    text = outputs[lang]
                    if text is not None and not isinstance(text, str):
                        raise ValueError('Invalid decoded text')
                    correct = check_answer(text or '', row['answer'], lang)
                    scores[path, lang] = correct
                    counts = cells[run['seed'], *cell(row), path, lang]
                    counts.update(n=1, semantic=int(correct), mask_errors=errors,
                                  raw=int(text == render_answer(row['answer'], lang)),
                                  exhausted=int(text is None))
            differences[row['world'], row['template']].append(scores['en', 'en'] - scores['structured', 'en'])

    tasks = defaultdict(list)
    for world, pair in pairs.items():
        tasks[rows[pair[0]]['task']].append(world)
    summary = {}
    for task, ids in tasks.items():
        # Collapse each matched pair and repeated seeds before estimating uncertainty.
        def estimate(values):
            return mean_estimate(values, clusters=ids).to_dict()
        by_seed = [[mean((differences[w, 0][s], differences[w, 1][s])) for w in ids] for s in range(3)]
        summary[task] = dict(primary=estimate([mean(v) for v in zip(*by_seed)]),
                             seeds=[estimate(v) for v in by_seed],
                             interaction=estimate([mean(differences[w, 1]) - mean(differences[w, 0]) for w in ids]))
    detail = []
    for (seed, task, op, depth, template, path, lang), c in sorted(cells.items()):
        n = c['n']
        detail.append(dict(seed=seed, task=task, operation=op, depth=depth, template=template,
                           path=path, output=lang, n=n, semantic=c['semantic']/n, raw=c['raw']/n,
                           decode_failure=c['exhausted']/n, mask_error=c['mask_errors']/(32*n)))
    return dict(tasks=summary, cells=detail)
