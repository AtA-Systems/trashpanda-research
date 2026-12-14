"""One independent unit per world; retain the three checkpoint-specific means."""
from statistics import mean

from trashpanda.bench.stats import mean_estimate
from trashpanda.cognition.tasks import execute
from scripts.query_core import ARMS


def score(pair, answers):
    gold = [execute(q)[0] for q in pair]
    if len(set(gold)) != 2 or len(answers) != 2:
        raise ValueError('Invalid counterfactual')
    return dict(both=int(answers == gold), changed=int(answers[0] != answers[1]),
                accuracy=mean(x == y for x, y in zip(answers, gold)), exhausted=answers.count(None)/2)


def summarize(pairs, predictions):
    from scripts.query_data import GROUPS
    if len(pairs) != len(GROUPS)*256 or len(predictions) != 3 or any(
            set(run) != set(ARMS) or any(len(v) != len(pairs) for v in run.values()) for run in predictions):
        raise ValueError('Incomplete study')
    results = {}
    for index, name in enumerate(GROUPS):
        idx = range(index*256, (index+1)*256)
        arms, values = {}, {}
        for arm in ARMS:
            rows = [[score(pairs[i], run[arm][i]) for i in idx] for run in predictions]
            arms[arm] = {k: mean(r[k] for seed in rows for r in seed) for k in rows[0][0]}
            arms[arm]['by_seed'] = [mean(r['both'] for r in seed) for seed in rows]
            values[arm] = [mean(r['both'] for r in world) for world in zip(*rows, strict=True)]
        contrasts = {}
        for a, b in [('paired', 'repeat'), ('paired', 'frozen'), ('repeat', 'frozen')]:
            contrasts[a+'-'+b] = mean_estimate([x-y for x, y in zip(values[a], values[b], strict=True)]).to_dict()
        results[name] = dict(arms=arms, contrasts=contrasts)
    return results
