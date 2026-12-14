"""13C2 matched native-width cohorts, disjoint from historical reasoning studies."""
import random
from scripts import query_data, role_data, capacity_data
from scripts.fidelity.worlds import world_id
from scripts.role_data import GROUPS


def generate():
    history = query_data.history()
    seen = set()
    for generator in (query_data.generate,role_data.generate,capacity_data.generate):
        prior = generator()
        streams = prior['train'] if generator is capacity_data.generate else [prior['train']]
        for stream in streams + [[prior['test']]]:
            seen.update(query_data.fact_id(t) for batch in stream for cases in batch for t in cases)

    def fresh(rng, group, test):
        for _ in range(10000):
            pair = role_data.sample(rng,group,test)
            key = query_data.fact_id(pair[0])
            if key not in seen and world_id(pair[0]) not in history:
                seen.add(key)
                return pair
        raise ValueError('Pair generation exhausted')

    rng = random.Random(13200)
    test = [fresh(rng,g,True) for g in GROUPS for _ in range(128)]
    calibration = [fresh(rng,g,True) for g in GROUPS for _ in range(32)]
    train = []
    for seed in range(13201,13204):
        rng = random.Random(seed)
        train.append([[fresh(rng,g,False) for g in GROUPS[:4]] for _ in range(800)])
    return dict(train=train,test=test,calibration=calibration)
