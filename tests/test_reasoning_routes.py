import json
import time

import pytest
import torch

from scripts.reasoning import codecs, routes, run
from scripts.swaps import run as engine


def test_route_splits_and_ground_truth():
    torch.set_num_threads(1)
    seen = set()
    root = routes.base('isolation', 97)
    for split in routes.SIZES:
        tokens, hops, answers = routes.cases(root, split, 6 if split == 'test' else 3)
        for row, hop, expected in zip(tokens.tolist(), hops.tolist(), answers.tolist()):
            graph = dict(zip(row[:20:2], row[1:20:2]))
            key = tuple(sorted(graph.items()))
            assert key not in seen
            seen.add(key)
            assert sorted(graph.values()) == sorted(graph) == list(range(10))
            curr = row[20]
            path = []
            for _ in range(10):
                curr = graph[curr]
                path.append(curr)
            assert len(set(path)) == 10 and path[hop] == expected
    assert len(seen) == sum(routes.SIZES.values())


@torch.no_grad()
def test_reader_oracle_and_interface_locality():
    torch.set_num_threads(1)
    study = routes.Routes('isolation')
    sample = study.test_data(97)
    oracle = routes.Reader()
    oracle.weights.copy_(torch.eye(10))
    canonical = sample['canonical']
    assert torch.equal(oracle(canonical).argmax(-1), sample['y'])
    assert torch.equal(oracle(canonical, limit=1).argmax(-1) == sample['y'], sample['group'] == 0)
    x = sample['symbol'][:32].clone()
    enc = codecs.encoder('symbol')
    initial = routes.encode(enc, x)
    x[:, 1:21] = 0
    assert torch.equal(initial[:, 0], routes.encode(enc, x)[:, 0])
    assert torch.equal(initial[:, -1], x[:, 21, :10])
    assert torch.equal(initial[:, -1, :6].sum(1).long(), sample['group'][:32]+1)


def test_monolith_identical_parameters_and_same_data():
    study = routes.Routes('monolith')
    specs = study.specs(97)
    nets = {}
    for spec in specs:
        torch.manual_seed(spec['seed'])
        nets[spec['id']] = study.model(spec)
    for name in ('joint','continuous'):
        joint = nets[name]
        for original, part in [(nets['in-symbol'], joint.perception), (nets['reader'], joint.reasoner),
                               (nets['out-symbol'], joint.output)]:
            torch.testing.assert_close(part.state_dict(), original.state_dict(), atol=0, rtol=0)
    test = study.test_data(97)['symbol'][:64]
    pipeline = nets['out-symbol'](nets['reader'](routes.encode(nets['in-symbol'], test)))
    torch.testing.assert_close(pipeline, nets['joint'](test), atol=0, rtol=0)
    assert sum(s['steps'] for s in specs[:3]) == specs[-1]['steps'] == specs[-2]['steps']
    modular = study.data(specs[0], 'train')
    direct = study.data(specs[-2], 'train')
    assert torch.equal(modular['y'], codecs.semantic_ids(direct['y'], 'symbol'))


@pytest.mark.parametrize('name', run.STUDIES)
def test_restart_all_models_and_inference_contract(name):
    torch.set_num_threads(1)
    study = run.experiment(name)
    fixture = run.freeze(name)['runs']['97']
    deadline = time.time()+600
    states = engine.train(study, fixture, 'cpu', deadline, 'initial')
    payload = engine.pack(dict(states=states, seed=97, plan='fixture'))
    assert len(payload) <= 10 * 1024**2
    restored = engine.unpack(payload, 'fixture', 97)
    engine.train(study, fixture, 'cpu', deadline, 'resume', restored)
    assert json.loads(json.dumps(study.DESIGN)) == study.DESIGN
    models = {s['id']:engine.selected(study, s, states[s['id']]['full'], 'cpu') for s in fixture['specs']}
    test = study.test_data(97)
    if name != 'tools':
        test.pop('y')
    with torch.no_grad():
        predictions = study.evaluate(97, models, test)
    assert study.REFERENCE in predictions
    assert all(p.shape==(4096,) and p.dtype==torch.long and p.min()>=0 and p.max()<10
               for p in predictions.values())
    if name == 'modalities':
        assert all(f'{a}/{b}' in predictions for a in codecs.MODES for b in codecs.MODES)
    if name == 'tools':
        row = dict(predictions={k:v.tolist() for k,v in predictions.items()})
        run.trace_tools(97,fixture,{k:s['full'] for k,s in states.items()},row,'cpu')
        assert len(row['calls'])==len(row['returns'])==2
