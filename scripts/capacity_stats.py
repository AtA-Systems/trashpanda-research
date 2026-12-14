"""Predeclared world-level contrasts and fixed-step state/slot/output diagnostics."""
from statistics import mean
from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.tasks import execute
from scripts.capacity_core import SHORT, LONG, WIDTHS


def budgets(flops):
    small, wide = WIDTHS
    matched = round(SHORT*flops[str(wide)]/flops[str(small)])
    if not SHORT < matched < LONG:
        raise ValueError('Invalid compute match')
    return {small:(SHORT, matched, LONG), wide:(SHORT, LONG)}


def score(pair, predictions):
    gold, traces = zip(*(execute(task) for task in pair))
    if gold[0] == gold[1] or len(predictions) != 2 or any(
            set(p) != {'state','slot','answer'} or any(len(x) != 8 for x in p.values()) for p in predictions):
        raise ValueError('Incomplete paired observation')
    def correct(key, i, target=gold):
        return int(all(p[key][i] == g for p,g in zip(predictions,target,strict=True)))
    answers = [correct('answer',i) for i in range(8)]
    slots = [correct('slot',i) for i in range(8)]
    final = [p['answer'][-1] for p in predictions]
    result = dict(both=answers[-1], individual=mean(x==y for x,y in zip(final,gold)),
                  changed=int(final[0]!=final[1]), exhausted=final.count(None)/2,
                  slot_not_answer=slots[-1]*(1-answers[-1]))
    for i in range(8):
        result[f'answer{i+1}'] = answers[i]
        result[f'slot{i+1}'] = slots[i]
    if pair[0]['family'] == 'graph':
        depth = len(traces[0])
        for i, target in enumerate(zip(*traces,strict=True)):
            result[f'state{i+1}'] = correct('state', i, target)
        result['early_loss'] = answers[depth-1]*(1-answers[-1])
        result['late_gain'] = (1-answers[depth-1])*answers[-1]
        result['terminal_not_answer'] = result[f'state{depth}']*(1-answers[-1])
    return result


def summarize(test, runs, flops):
    from scripts.capacity_data import GROUPS
    steps = budgets(flops)
    keys = [f'{w}-{n}' for w, ns in steps.items() for n in ns]
    if len(test) != 128*len(GROUPS) or len(runs) != 3 or any(
            set(r) != set(keys) or any(len(v) != len(test) for v in r.values()) for r in runs):
        raise ValueError('Incomplete study')
    a,b,c,d,e = keys
    contrasts = {'width_short':(d,a),'width_long':(e,c),'compute':(d,b),'duration_small':(c,a),
                 'duration_wide':(e,d)}
    out = {}
    for j, group in enumerate(GROUPS):
        idx = range(j*128,(j+1)*128)
        cells, values = {}, {}
        for key in keys:
            scores = [[score(test[i],r[key][i]) for i in idx] for r in runs]
            seeds = [{k:mean(x[k] for x in rows) for k in rows[0]} for rows in scores]
            cells[key] = dict(seeds=seeds, means={k:mean(s[k] for s in seeds) for k in seeds[0]})
            values[key] = [mean(x['both'] for x in world) for world in zip(*scores,strict=True)]
        deltas = {k:mean_estimate([x-y for x,y in zip(values[p],values[q],strict=True)]).to_dict()
                  for k,(p,q) in contrasts.items()}
        out[group] = dict(cells=cells,contrasts=deltas)
    return out
