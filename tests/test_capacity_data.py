from scripts import capacity_data, query_data, run_capacity
from trashpanda.cognition.tasks import execute, LABELS
from trashpanda.provenance.core import parse_json


def test_capacity_fixture():
    data = capacity_data.generate()
    plan = parse_json(run_capacity.PLAN.read_bytes())
    assert run_capacity.manifest(data) == plan
    assert plan['budgets'] == {'256':[200,725,800],'512':[200,800]}
    assert len(data['train']) == 3 and all(len(s)==800 for s in data['train'])
    seen = set()
    batches = [batch for s in data['train'] for batch in s]
    assert all(len(b)==4 for b in batches) and len(data['test']) == 768
    for batch in batches+[data['test']]:
        test = len(batch) == 768
        for j,(a,b) in enumerate(batch):
            group = capacity_data.GROUPS[j//128 if test else j]
            key = query_data.fact_id(a)
            assert key == query_data.fact_id(b) and key not in seen
            seen.add(key)
            assert execute(a)[0] != execute(b)[0]
            if group == 'variables':
                assert a['instructions'] == b['instructions']
            else:
                assert a['edges'] == b['edges'] and a['start'] == b['start']
                diffs = [i for i,(x,y) in enumerate(zip(a['labels'],b['labels'],strict=True)) if x!=y]
                assert diffs == [int(group.startswith('long_')) + int(group.endswith('late'))]
                if group != 'one':
                    labels = {e[1] for e in a['edges']}
                    if group.startswith('long_'):
                        labels.remove(a['labels'][0])
                    assert len(labels)==4 and (sum(map(LABELS.index,labels))%4==0)==test
