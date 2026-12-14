from scripts import query_data, run_query
from scripts.fidelity.worlds import world_id
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json


def test_worlds_and_plan():
    data = query_data.generate()
    assert run_query.manifest(data) == parse_json(run_query.PLAN.read_bytes())
    assert len(data['train']) == 400 and len(data['test']) == 1024
    seen = query_data.history()
    for batch in data['train']:
        assert [a['family'] for a, b in batch] == ['graph']*4 + ['variables']*4
    pairs = [p for batch in data['train'] for p in batch] + data['test']
    assert len({query_data.fact_id(a) for a,b in pairs}) == len(pairs)
    for i, (a, b) in enumerate(pairs):
        key = world_id(a)
        assert key == world_id(b) and key not in seen
        seen.add(key)
        assert execute(a)[0] != execute(b)[0]
        size = 3 if i >= 3200+512 else 2
        if a['family'] == 'graph':
            assert a['edges'] == b['edges'] and a['start'] == b['start']
            assert a['labels'][:-2] == b['labels'][:-2]
            assert a['labels'][-1] == b['labels'][-1]
            assert len(a['labels']) == size and len(a['edges']) == size+2
            assert sum(e[1] == a['labels'][-1] for e in a['edges']) == 2
        else:
            assert a['instructions'] == b['instructions'] and len(a["instructions"]) == size+1
            assert a['target'] != b['target']
