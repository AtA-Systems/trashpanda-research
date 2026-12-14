"""Replay the 12B field, binding and paired-intervention measurements."""
from collections import Counter, defaultdict
from statistics import mean

from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.tasks import FIELDS, check_answer
from scripts.slot_probe import SOURCES, PATHS, BATCH

COLUMNS = ('op', 'left', 'operand', 'edge_label', 'query', 'path_label')


def field_scores(gold, observed):
    if len(observed) != len(gold) or any(len(r) != 6 or any(type(x) is not int or not 0 <= x < len(FIELDS)
                                                         for x in r) for r in observed):
        raise ValueError('Invalid readout')
    result = {}
    for i, name in enumerate(COLUMNS):
        pairs = [(a[i], b[i]) for a, b in zip(gold, observed) if a[i] != 0]
        if pairs:
            result[name] = mean(a == b for a, b in pairs)
            left, right = zip(*pairs)
            result[name + '_bag'] = sum((Counter(left) & Counter(right)).values()) / len(left)
    facts = lambda fields: Counter(tuple(r[:4]) for r in fields)
    result['fact_bag'] = sum((facts(gold) & facts(observed)).values()) / len(gold)
    result['fact_ordered'] = mean(a[:4] == b[:4] for a, b in zip(gold, observed))
    result['all_exact'] = int(gold == observed)
    return result


def summarize(rows, runs):
    if [r['seed'] for r in runs] != [0, 1, 2] or not rows:
        raise ValueError('Require three ordered seeds')
    cells = defaultdict(list)
    twins = defaultdict(dict)
    for run in runs:
        for i, (r, p) in enumerate(zip(rows, run['rows'], strict=True)):
            donor = rows[i // BATCH * BATCH + (i + 1) % BATCH]
            if (any(r[k] != p[k] for k in ('world', 'group', 'template')) or
                    p['donor'] != donor['world'] or p['donor'] == r['world'] or
                    set(p['answers']) != set(PATHS) or set(p['fields']) != set(SOURCES)):
                raise ValueError('Misaligned row or missing intervention')
            scores = {k: int(check_answer(v or '', r['answer'], 'en')) for k, v in p['answers'].items()}
            scores['early_gain'] = scores['early'] - scores['matched']
            scores['late_gain'] = scores['late'] - scores['matched']
            for name in ('early', 'late'):
                scores[name + '_specific'] = scores[name] - scores['wrong_' + name]
            for source in SOURCES:
                for k, v in field_scores(r['fields'], p['fields'][source]).items():
                    scores[source + '.' + k] = v
            if r['group'].startswith('fork_'):
                twins[run['seed'], r['world'], r['template']][r['group']] = (r['answer'], p['answers'])
            group = 'fork' if r['group'].startswith('fork_') else r['group']
            cells[group, r['depth'], r['template'], run['seed']].append((r['world'], scores))

    def average(items):
        return {k: mean(v[k] for _, v in items) for k in items[0][1]}

    detail = [dict(group=g, depth=d, template=t, seed=s, scores=average(items))
              for (g, d, t, s), items in sorted(cells.items())]
    groups = {}
    for group in sorted({k[0] for k in cells}):
        items = [item for k, vs in cells.items() if k[0] == group for item in vs]
        estimates = {}
        for key in ('early_gain', 'late_gain', 'early_specific', 'late_specific'):
            estimates[key] = mean_estimate([v[key] for _, v in items],
                                           clusters=[w for w, _ in items]).to_dict()
        groups[group] = dict(scores=average(items), contrasts=estimates)
    forks = defaultdict(Counter)
    for pair in twins.values():
        a, b = pair['fork_a'], pair['fork_b']
        if a[0] == b[0]:
            raise ValueError('Fork must change the correct answer')
        for path in ('anchor', 'natural', 'matched'):
            x, y = a[1][path], b[1][path]
            forks[path].update(n=1, changed=int(x != y),
                               both=int(check_answer(x or '', a[0], 'en') and check_answer(y or '', b[0], 'en')))
    return dict(groups=groups, cells=detail, fork_pairs=dict(forks))
