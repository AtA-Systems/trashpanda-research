"""Fresh 12B worlds, including pairs that differ in only the last requested label."""
import random
from collections import Counter

from scripts.fidelity import worlds
from trashpanda.cognition import data, tasks


def cell(row):
    return row['group'], row['depth'], row['template']


def graph(rng, depth, group, answer, alternative):
    nodes = rng.sample([x for x in tasks.ENTITIES if x not in (answer, alternative)], depth)
    labels = rng.sample(tasks.LABELS, depth + 1)
    path = nodes + [answer]
    edges = [[path[i], labels[i], path[i+1]] for i in range(depth)]
    if group != 'chain':
        edges.append([nodes[-1], labels[-1], alternative if group == 'fork' else answer])
    rng.shuffle(edges)
    return dict(family='graph', start=nodes[0], edges=edges, labels=labels[:-1]), labels[-1]


def generate():
    seen, vocab = worlds.reference()
    seen.update(r['world'] for split in worlds.generate().values() for r in split)
    rng = random.Random(12002)
    rows = []

    def add(task, group):
        for row in worlds.variants(task, depth, 'diagnostic', vocab):
            rows.append(dict(row, group=group))

    for depth in (2, 4, 6):
        for group in ('chain', 'converge', 'fork'):
            for _ in range(4):
                answers = rng.sample(tasks.ENTITIES, 8)
                for i, answer in enumerate(answers):
                    alternative = answers[(i + 1) % 8]
                    for _ in range(1000):
                        task, label = graph(rng, depth, group, answer, alternative)
                        if worlds.world_id(task) not in seen:
                            break
                    else:
                        raise ValueError('Graph generation exhausted')
                    seen.add(worlds.world_id(task))
                    if group == 'fork':
                        add(task, 'fork_a')
                        add(dict(task, labels=task['labels'][:-1]+[label]), 'fork_b')
                    else:
                        add(task, group)
        needed = Counter({(op, v): 4 for op in ('set', 'copy') for v in tasks.VALUES})
        for _ in range(100_000):
            if not needed.total():
                break
            task = data._world(rng, 'variables', depth, 0)[0][0][0]
            key = worlds.operation(task), tasks.execute(task)[0]
            if needed[key] and worlds.world_id(task) not in seen:
                seen.add(worlds.world_id(task))
                needed[key] -= 1
                add(task, key[0])
        if needed.total():
            raise ValueError('Variable generation exhausted')
    rng.shuffle(rows)
    return sorted(rows, key=cell)
