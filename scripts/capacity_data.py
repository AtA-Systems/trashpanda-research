"""Fresh matched 13C streams and one common paired test."""
import random
from scripts import query_data, role_data
from scripts.role_data import GROUPS
from scripts.fidelity.worlds import world_id


def generate():
    history = query_data.history()
    seen = set()
    for generator in (query_data.generate,role_data.generate):
        prior = generator()
        for batch in prior['train'] + [prior['test']]:
            for cases in batch:
                seen.update(query_data.fact_id(t) for t in cases)

    def fresh(rng, group, test):
        for _ in range(10000):
            pair = role_data.sample(rng,group,test)
            key = query_data.fact_id(pair[0])
            if key not in seen and world_id(pair[0]) not in history:
                seen.add(key)
                return pair
        raise ValueError('Pair generation exhausted')

    rng = random.Random(13030)
    test = [fresh(rng,g,True) for g in GROUPS for _ in range(128)]
    train = []
    for seed in range(13031,13034):
        rng = random.Random(seed)
        train.append([[fresh(rng,g,False) for g in GROUPS[:4]] for _ in range(800)])
    return dict(train=train,test=test)
