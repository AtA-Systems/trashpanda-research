"""Fresh fact/query interventions and disjoint four-label sets for 13B."""
from copy import deepcopy
import random
from trashpanda.cognition import tasks
from scripts import query_data
from scripts.fidelity.worlds import world_id

GROUPS = ('one', 'early', 'late', 'variables', 'long_early', 'long_late')


def sample(rng, group, test):
    if group == 'variables':
        return query_data.sample(rng, group)
    start, left, right, a, b, c, d, prefix = rng.sample(tasks.ENTITIES, 8)
    while True:
        x, y, z, w, first = rng.sample(tasks.LABELS, 5)
        if group == 'one' or (sum(tasks.LABELS.index(k) for k in (x,y,z,w)) % 4 == 0) == test:
            break
    edges = [[start,x,left], [start,y,right]]
    paths = [[x],[y]]
    if group != 'one':
        edges.extend([[left,z,a], [left,w,b], [right,z,c], [right,w,d]])
        if group.endswith('early'):
            common = rng.choice([z,w])
            paths = [[x,common], [y,common]]
        else:
            common = rng.choice([x,y])
            paths = [[common,z], [common,w]]
    if group.startswith('long_'):
        edges.append([prefix,first,start])
        start = prefix
        paths = [[first]+p for p in paths]
    rng.shuffle(edges)
    rng.shuffle(paths)
    return [dict(family='graph', start=start, edges=edges, labels=p) for p in paths]


def intervene(rng, pair):
    a,b = pair
    x,y = [tasks.execute(t)[0] for t in pair]
    relevant, irrelevant = deepcopy(a), deepcopy(a)
    graph = a['family'] == 'graph'
    key = 'edges' if graph else 'instructions'
    for row in relevant[key]:
        row[2] = {x:y, y:x}.get(row[2],row[2])
    rows = irrelevant[key]
    if graph and len(rows) > 2:
        sources = {row[0] for row in rows}
        u,v = [row for row in rows if row[2] not in sources | {x,y}]
        u[2],v[2] = v[2],u[2]
    else:
        symbols = tasks.ENTITIES if graph else tasks.VALUES
        used = {s for row in rows for s in row}
        target, = [row for row in rows if row[2] == y]
        target[2] = rng.choice([s for s in symbols if s not in used])
    return [a,b,relevant,irrelevant]


def generate():
    rng = random.Random(13002)
    seen = query_data.history()
    prior = query_data.generate()
    facts = {query_data.fact_id(a) for batch in prior['train']+[prior['test']] for a,b in batch}

    def fresh(group, test=False):
        for _ in range(10000):
            pair = sample(rng,group,test)
            items = intervene(rng,pair) if test else pair
            worlds = [items[0], *items[2:]]
            ids = {query_data.fact_id(t) for t in worlds}
            if len(ids) == len(worlds) and ids.isdisjoint(facts) and all(world_id(t) not in seen for t in worlds):
                facts.update(ids)
                return items
        raise ValueError('Generation exhausted')

    train = [[fresh(g) for g in GROUPS[:4] for _ in range(2)] for _ in range(400)]
    test = [fresh(g,True) for g in GROUPS for _ in range(128)]
    return dict(train=train,test=test)
