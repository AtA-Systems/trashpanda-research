"""13A: each world has two equally valid questions with different answers."""
import random

from trashpanda.cognition import tasks
from scripts import slot_worlds
from scripts.fidelity import worlds

GROUPS = ('graph', 'variables', 'prefix', 'distractor')


def sample(rng, group):
    if group in ('graph', 'prefix'):
        root, a, b, x, y, start = rng.sample(tasks.ENTITIES, 6)
        left, right, last, first = rng.sample(tasks.LABELS, 4)
        edges = [[root,left,a], [root,right,b], [a,last,x], [b,last,y]]
        prefix = []
        if group == 'prefix':
            edges.append([start,first,root])
            prefix = [first]
        rng.shuffle(edges)
        pair = [dict(family='graph', edges=edges, start=start if prefix else root,
                     labels=prefix+[label,last]) for label in (left, right)]
    else:
        keys = rng.sample(tasks.ENTITIES, 4 if group == 'distractor' else 3)
        values = rng.sample(tasks.VALUES, len(keys))
        instructions = [['set', k, v] for k, v in zip(keys, values, strict=True)]
        rng.shuffle(instructions)
        pair = [dict(family='variables', instructions=instructions, target=k) for k in keys[:2]]
    rng.shuffle(pair)
    return pair


def fact_id(task):
    # These distinct assignments commute. Exclude reordered facts as well.
    if task['family'] == 'variables':
        return worlds.world_id(dict(task, instructions=sorted(task['instructions'])))
    return worlds.world_id(task)


def history():
    seen, _ = worlds.reference()
    seen.update(r['world'] for split in worlds.generate().values() for r in split)
    seen.update(r['world'] for r in slot_worlds.generate())
    return seen


def generate():
    rng = random.Random(13001)
    seen = history()
    facts = set()

    def fresh(group):
        for _ in range(10000):
            pair = sample(rng, group)
            key = worlds.world_id(pair[0])
            fact = fact_id(pair[0])
            if key not in seen and fact not in facts:
                facts.add(fact)
                seen.add(key)
                return pair
        raise ValueError('World generation exhausted')

    train = [[fresh(g) for g in GROUPS[:2] for _ in range(4)] for _ in range(400)]
    test = [fresh(g) for g in GROUPS for _ in range(256)]
    return dict(train=train, test=test)
