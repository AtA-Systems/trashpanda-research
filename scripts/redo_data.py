"""One deterministic 13B redo dataset shared by all six fits."""
from functools import cache
import random

from scripts import query_data, role_data

TEST_SEED = 13020
VALIDATION_SEED = 13021
TRAIN_SEED = 13022
TRAIN_GROUPS = role_data.GROUPS[:4]


@cache
def _history():
    # M1/12 graphs already use sorted edges. Their variable programs cannot
    # set three distinct keys (the third key is only written by copy).
    seen = query_data.history()
    for generate_prior in (query_data.generate, role_data.generate):
        prior = generate_prior()
        for batch in prior['train'] + [prior['test']]:
            for a, _, *interventions in batch:
                seen.update(query_data.fact_id(t) for t in (a, *interventions))
    return frozenset(seen)


def generate():
    history = _history()
    held_out = set()
    branching_train = set()

    def draw(rng, group, *, test=False, batch=None):
        for _ in range(10_000):
            pair = role_data.sample(rng, group, test)
            items = role_data.intervene(rng, pair) if test else pair
            # Both questions share one fact set; reserve each edit separately.
            ids = {query_data.fact_id(t) for t in (items[0], *items[2:])}
            if len(ids) != len(items) - 1 or not ids.isdisjoint(held_out):
                continue
            if batch is None:
                if not ids.isdisjoint(history):
                    continue
                held_out.update(ids)
            else:
                if not ids.isdisjoint(batch) or not ids.isdisjoint(branching_train):
                    continue
                batch.update(ids)
                if group in ('early', 'late'):
                    branching_train.update(ids)
            return items
        raise ValueError(f'Generation exhausted for {group}')

    rng = random.Random(TEST_SEED)
    test = [draw(rng, g, test=True) for g in role_data.GROUPS for _ in range(128)]
    # Validation uses in-distribution label sets, never the test-only residue.
    rng = random.Random(VALIDATION_SEED)
    validation = {g: [draw(rng, g) for _ in range(128)] for g in TRAIN_GROUPS}
    rng = random.Random(TRAIN_SEED)
    train = []
    for _ in range(10_000):
        batch = set()
        train.append([draw(rng, g, batch=batch) for g in TRAIN_GROUPS for _ in range(2)])
    return dict(test=test, validation=validation, train=train)
