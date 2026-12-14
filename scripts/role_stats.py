"""Paired estimates with one independent observation per base world."""
from statistics import mean
from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.tasks import execute
from scripts.role_core import ARMS


def score(quartet, predictions):
    if len(predictions) != 4 or any(len(p['states']) != 8 for p in predictions):
        raise ValueError('Expected four outcomes and eight readouts each')
    gold, traces = zip(*(execute(t) for t in quartet))
    answers = [p['answer'] for p in predictions]
    if gold[0] == gold[1] or gold[0] == gold[2] or gold[0] != gold[3]:
        raise ValueError('Invalid intervention')
    ok = [a == b for a,b in zip(answers, gold, strict=True)]
    both = int(ok[0] and ok[1])
    scores = dict(both=both, accuracy=mean(ok[:2]), changed=int(answers[0] != answers[1]),
                  relevant=int(ok[0] and ok[2]), irrelevant=int(ok[0] and ok[3]),
                  all_four=int(all(ok)), exhausted=answers.count(None)/4)
    if quartet[0]['family'] == 'graph':
        for step in range(len(traces[0])):
            scores[f'step{step+1}'] = int(all(predictions[k]['states'][step] == traces[k][step]
                                              for k in (0, 1)))
        branch = next(i for i,(a,b) in enumerate(zip(*traces[:2])) if a != b)
        scores['branch'] = scores[f'step{branch+1}']
        scores['branch_and_answer'] = scores['branch']*both
        scores['terminal'] = scores[f'step{len(traces[0])}']
        scores['terminal_and_answer'] = scores['terminal']*both
    return scores


def summarize(test, runs):
    from scripts.role_data import GROUPS
    if len(test) != len(GROUPS)*128 or len(runs) != 3 or any(
            set(r) != set(ARMS) or any(len(x) != len(test) for x in r.values()) for r in runs):
        raise ValueError('Incomplete experiment')
    results = {}
    for j, group in enumerate(GROUPS):
        idx = range(j*128, (j+1)*128)
        arms, values = {}, {}
        for arm in ARMS:
            scores = [[score(test[i], run[arm][i]) for i in idx] for run in runs]
            by_seed = [{k: mean(row[k] for row in rows) for k in rows[0]} for rows in scores]
            arms[arm] = dict(by_seed=by_seed, means={k: mean(seed[k] for seed in by_seed) for k in by_seed[0]})
            values[arm] = [mean(r['both'] for r in world) for world in zip(*scores, strict=True)]
        delta = mean_estimate([s-m for s,m in zip(values['separate'], values['mixed'], strict=True)])
        results[group] = dict(arms=arms, delta=delta.to_dict())
    return results
