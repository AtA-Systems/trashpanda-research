from scripts import role_data, query_data, run_roles
from trashpanda.cognition.tasks import execute, LABELS
from trashpanda.provenance.core import parse_json


def test_frozen_worlds_and_interventions():
    data = role_data.generate()
    assert run_roles.manifest(data) == parse_json(run_roles.PLAN.read_bytes())
    assert len(data['train']) == 400 and len(data['test']) == 768
    seen = set()
    for test,batch in [(False, b) for b in data['train']] + [(True,data['test'])]:
        if not test:
            assert len(batch) == 8
        for i,items in enumerate(batch):
            group = role_data.GROUPS[i//(128 if test else 2)]
            a,b = items[:2]
            key = 'edges' if group != 'variables' else 'instructions'
            assert a[key] == b[key] and execute(a)[0] != execute(b)[0]
            for task in [a,*items[2:]]:
                uid = query_data.fact_id(task)
                assert uid not in seen
                seen.add(uid)
            if key == 'edges':
                assert a['start'] == b['start']
                diffs = [k for k,(x,y) in enumerate(zip(a['labels'],b['labels'],strict=True)) if x != y]
                assert diffs == [int(group.startswith('long_'))+int(group.endswith('late'))]
                if group != 'one':
                    labels = {r[1] for r in a[key]}
                    if group.startswith('long_'):
                        labels.remove(a['labels'][0])
                    assert len(labels) == 4 and (sum(map(LABELS.index,labels))%4 == 0) == test
            if test:
                _,_,c,d = items
                assert execute(c)[0] == execute(b)[0] and execute(d)[0] == execute(a)[0]
                for t in (c,d):
                    assert t[key] != a[key] and dict(t, **{key:a[key]}) == a
    assert len(seen) == 3200 + 3*768
