"""Independent checks for one sampled 14F v2 pair or quartet."""
from hashlib import sha256

from trashpanda.cognition import tasks
from trashpanda.provenance.core import canonical_bytes


def _graph(group, a, b):
    root, edges = a['start'], a['edges']
    hops = 1 if group == 'one' else 2
    if root not in tasks.ENTITIES or b['start'] != root or any(
            not isinstance(t['labels'], list) or len(t['labels']) != hops for t in (a, b)):
        raise ValueError('Invalid start or path length')
    diff = [j for j in range(hops) if a['labels'][j] != b['labels'][j]]
    if diff != [int(group == 'late')]:
        raise ValueError('Wrong query split')

    outgoing = {}
    children = set()
    destinations = set()
    for src, label, dst in edges:
        if src not in tasks.ENTITIES or label not in tasks.LABELS or dst not in tasks.ENTITIES:
            raise ValueError('Invalid edge symbol')
        outgoing.setdefault(src, set()).add(label)
        destinations.add(dst)
        if src == root:
            children.add(dst)
    first = outgoing.get(root, set())
    if len(destinations) != len(edges) or root in destinations or len(children) != 2 or len(first) != 2:
        raise ValueError('Invalid rooted tree')
    if hops == 2:
        left, right = children
        second = outgoing.get(left, set())
        if len(second) != 2 or outgoing.get(right) != second or first & second:
            raise ValueError('Invalid branching labels')
        if sum(map(tasks.LABELS.index, first | second)) % 4:
            raise ValueError('Wrong label residue')


def _lookup(a, b):
    rows = a['instructions']
    if any(op != 'set' or k not in tasks.ENTITIES or v not in tasks.VALUES for op, k, v in rows):
        raise ValueError('Invalid assignment')
    keys = [k for _, k, _ in rows]
    if len(set(keys)) != 3 or len({v for _, _, v in rows}) != 3 or any(
            t['target'] not in keys for t in (a, b)):
        raise ValueError('Invalid lookup keys, values or targets')


def _changes(a, edit, key):
    if edit | {key: a[key]} != a:
        raise ValueError('Edit changed question')
    changes = {}
    for before, after in zip(a[key], edit[key], strict=True):
        if before[:2] != after[:2]:
            raise ValueError('Edit changed fact order or operands')
        if before[2] != after[2]:
            changes[before[2]] = after[2]
    return changes


def check(group, cases, denied, trained, used):
    """Return canonical fact IDs and pre-13D exposure flags, without reserving IDs."""
    if group not in ('one', 'early', 'late', 'variables') or len(cases) != (2 if group == 'one' else 4):
        raise ValueError('Wrong task or arity')
    lookup = group == 'variables'
    if lookup:
        family, key, size = 'variables', 'instructions', 3
        fields = {'family', key, 'target'}
    else:
        family, key, size = 'graph', 'edges', 2 if group == 'one' else 6
        fields = {'family', key, 'start', 'labels'}
    for t in cases:
        if not isinstance(t, dict) or t.keys() != fields or t['family'] != family:
            raise ValueError('Wrong task schema')
        rows = t[key]
        if not isinstance(rows, list) or len(rows) != size or any(
                not isinstance(row, list) or len(row) != 3 for row in rows):
            raise ValueError('Invalid fact rows')
    a, b, *edits = cases
    if a[key] != b[key]:
        raise ValueError('Changed base facts or order')
    if lookup:
        _lookup(a, b)
    else:
        _graph(group, a, b)
    x, y = tasks.execute(a)[0], tasks.execute(b)[0]
    if x == y:
        raise ValueError('Identical answers')
    if edits:
        relevant, irrelevant = (_changes(a, t, key) for t in edits)
        if relevant != {x: y, y: x}:
            raise ValueError('Expected answer swap')
        if lookup:
            values = {v for _, _, v in a[key]}
            if irrelevant.keys() != {y} or irrelevant[y] not in tasks.VALUES or irrelevant[y] in values:
                raise ValueError('Expected fresh value for B')
        else:
            leaves = {dst for _, _, dst in a[key]} - {src for src, _, _ in a[key]}
            u, v = leaves - {x, y}
            if irrelevant != {u: v, v: u}:
                raise ValueError('Expected swap of unqueried leaves')
        if [tasks.execute(t)[0] for t in edits] != [y, x]:
            raise ValueError('Invalid edit answers')

    ids = tuple(sha256(canonical_bytes([family, sorted(t[key])])).hexdigest() for t in (a, *edits))
    if len(set(ids)) != len(ids) or not denied.isdisjoint(ids) or not used.isdisjoint(ids):
        raise ValueError('Fact collision')
    flags = tuple(identity in trained for identity in ids)
    if group != 'one' and (flags[0] if lookup else any(flags)):
        raise ValueError('Historical training overlap')
    return ids, flags
