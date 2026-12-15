from scripts import query_data, redo_data, role_data
from trashpanda.cognition.tasks import LABELS, execute


def facts(task):
    rows = task['edges'] if task['family'] == 'graph' else task['instructions']
    return tuple(sorted(map(tuple, rows)))


def check_pair(pair, group, *, test=False):
    a, b = pair
    assert facts(a) == facts(b)
    assert execute(a)[0] != execute(b)[0]
    if group == 'variables':
        assert a['instructions'] == b['instructions'] and a['target'] != b['target']
    else:
        assert a['start'] == b['start'] and a['edges'] == b['edges']
        prefix = int(group.startswith('long_'))
        assert len(a['labels']) == (1 if group == 'one' else 2 + prefix)
        changed = [i for i, (x, y) in enumerate(zip(a['labels'], b['labels'], strict=True)) if x != y]
        assert changed == [prefix + int(group.endswith('late'))]
        if group != 'one':
            labels = {label for _, label, _ in a['edges']} - set(a['labels'][:prefix])
            assert len(labels) == 4
            assert (sum(map(LABELS.index, labels)) % 4 == 0) == test
    return facts(a)


def test_redo_splits_and_interventions():
    data = redo_data.generate()
    groups = role_data.GROUPS
    assert len(data['test']) == 128 * len(groups)
    assert tuple(data['validation']) == groups[:4]
    assert len(data['train']) == 10_000
    history = redo_data._history()
    held_out = set()

    def reserve(task):
        key = facts(task)
        assert key not in held_out
        assert query_data.fact_id(task) not in history
        held_out.add(key)

    for i, (a, b, relevant, irrelevant) in enumerate(data['test']):
        check_pair((a, b), groups[i // 128], test=True)
        assert execute(relevant)[0] == execute(b)[0]
        assert execute(irrelevant)[0] == execute(a)[0]
        for task in (a, relevant, irrelevant):
            reserve(task)
    for group, pairs in data['validation'].items():
        assert len(pairs) == 128
        for pair in pairs:
            check_pair(pair, group)
            reserve(pair[0])

    branching = set()
    for batch in data['train']:
        assert len(batch) == 8
        keys = set()
        for i, pair in enumerate(batch):
            group = groups[i // 2]
            key = check_pair(pair, group)
            assert key not in held_out and key not in keys
            keys.add(key)
            if group in ('early', 'late'):
                assert key not in branching
                branching.add(key)
