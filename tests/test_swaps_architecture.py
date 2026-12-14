"""CPU mechanics only: no optimizer updates or test scoring."""
import json

import torch

from scripts import interchangeable_bits as bits
from scripts.swaps import architecture as study


def test_streams_and_splits():
    streams = set()
    for r in (0, 1, 2, 97):
        specs = study.specs(r)
        assert json.loads(json.dumps([study.DESIGN, specs])) == [study.DESIGN, specs]
        assert len({s['id'] for s in specs}) == len(specs) == 6
        for role in ('encoder', 'decoder'):
            group = [s for s in specs if s['role'] == role]
            for field in ('seed', 'train_seed', 'validation_seed'):
                values = {s[field] for s in group}
                assert len(values) == 1 and not streams.intersection(values)
                streams.update(values)
        for offset in (6, 7):
            value = study._base(r) + offset
            assert value not in streams
            streams.add(value)
    for s in (specs[0], specs[3]):
        for split, n in [('train', 2048), ('validation', 512)]:
            actual = study.data(s, split)
            source = bits.make_data(s['role'], s[split + '_seed'], n)
            assert set(actual) == {'x', 'y'}
            assert torch.equal(actual['x'], source['x'])
            assert torch.equal(actual['y'], source['z' if s['role'] == 'encoder' else 'y'])


def test_models_and_controls():
    sample = study.test_data(0)
    assert sample['x'].shape == sample['z'].shape == (4096, 2, 16)
    assert sample['y'].shape == (4096,) and sample['y'].dtype == torch.long
    test = {k: v[:19] for k, v in sample.items()}
    nets = {}
    for s in study.specs(0):
        bits.seed_everything(s['seed'])
        net = study.model(s)
        assert 6000 <= sum(p.numel() for p in net.parameters()) <= 6700
        if s['family'] == 'mlp':
            assert bits.weight_hash(net.state_dict()) == bits.weight_hash(bits.model(s, 'cpu').state_dict())
        encoder = s['role'] == 'encoder'
        out = net(test['x' if encoder else 'z'])
        assert out.shape == ((19, 2, 16) if encoder else (19, 3))
        objective = study.loss(s, out, test['z' if encoder else 'y'])
        assert objective.ndim == 0 and objective.isfinite()
        objective.backward()
        assert all(p.grad.isfinite().all() for p in net.parameters())
        nets[s['id']] = net.eval()

    with torch.no_grad():
        seen = []
        hook = nets['decoder_mlp'].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        pred = study.evaluate(0, nets, {'x': test['x'], 'z': test['z']})
        hook.remove()
        assert set(pred) == {'sham'} | {f'{e}/{d}' for d in study.FAMILIES
                                       for e in (*study.FAMILIES, 'canonical', 'shuffled', 'zero')}
        assert all(p.shape == (19,) and p.dtype == torch.long for p in pred.values())
        assert torch.equal(pred['sham'], pred[study.REFERENCE])
        original, _, _, canonical, shuffled, zero, sham = seen
        assert torch.equal(original, sham) and torch.equal(canonical, test['z'])
        assert not zero.any() and not torch.equal(original, shuffled)
        assert sorted(original.tolist()) == sorted(shuffled.tolist())
        for e in study.FAMILIES:
            wire = nets['encoder_' + e](test['x'])
            for d in study.FAMILIES:
                assert torch.equal(pred[f'{e}/{d}'], nets['decoder_' + d](wire).argmax(-1))
