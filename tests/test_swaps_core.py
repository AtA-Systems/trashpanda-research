import json
from itertools import product

import pytest
import torch

from scripts.swaps import core


def test_specs_and_streams():
    streams = []
    for seed in (0, 1, 2, 97):
        specs = core.specs(seed)
        assert json.loads(json.dumps([core.DESIGN, specs])) == [core.DESIGN, specs]
        assert {s['id'] for s in specs} == {'E0', 'E1', 'C0', 'C1', 'D0', 'D1'}
        assert all(s['steps'] % 100 == 0 and s['lr'] > 0 for s in specs)
        streams.extend(s['seed'] + i for s in specs for i in (0, 10, 20))
        streams.append(core._base(seed) + 30)
    assert len(set(streams)) == len(streams)
    with pytest.raises(KeyError):
        core.data(specs[0], 'test')


def test_independent_data_and_objectives():
    hashes = set()
    parameters = 0
    for s in core.specs(0):
        net = core.model(s)
        parameters += sum(p.numel() for p in net.parameters())
        for split, n in [('train', 2048), ('validation', 512)]:
            batch = core.data(s, split)
            assert set(batch) == {'x', 'y'}
            assert core.bits.data_digest(batch) == core.bits.data_digest(core.data(s, split))
            x, y = batch['x'], batch['y']
            hashes.add(core.bits.data_digest({'x': x[:512]}))
            assert x.device.type == y.device.type == 'cpu'
            assert len(x) == len(y) == n
            if s['role'] == 'encoder':
                assert x.shape == y.shape == (n, 2, 16)
                assert (y.abs() == .25).all()
            elif s['role'] == 'core':
                assert x.shape == (n, 2, 16) and y.shape == (n, 16)
                assert torch.equal(y.unique(dim=0), core._answers().unique(dim=0))
                assert 0 < (x.abs() - .25).abs().max() <= 4 / 64
            else:
                assert x.shape == (n, 16) and y.shape == (n,) and y.dtype == torch.long
                assert 0 < (x - core._answers()[y]).abs().max() <= 4 / 64
        value = core.loss(s, net(x[:8]), y[:8])
        assert value.ndim == 0 and value.isfinite()
        value.backward()
        assert all(p.grad is not None for p in net.parameters())
    assert parameters < 300000 and len(hashes) == 12


def test_controls_and_matrix_without_labels():
    batch = core.test_data(0)
    assert batch['y'].shape == (4096,) and batch['y'].dtype == torch.long
    assert torch.equal(batch['answer'], core._answers()[batch['y']])
    assert not torch.equal(batch['x'], core.test_data(1)['x'])
    # Deliberately distinct, deterministic stand-ins expose routing mistakes.
    models = {'E0': lambda x: x, 'E1': lambda x: -x,
              'C0': lambda z: z[:, 0], 'C1': lambda z: z[:, 1],
              'D0': lambda a: a @ core._answers().T, 'D1': lambda a: -a[:, :3]}
    test = {k: v[:64] for k, v in batch.items() if k != 'y'}
    out = core.evaluate(0, models, test)
    assert core.REFERENCE == 'E0/C0/D0' and len(out) == 20
    assert all(t.shape == (64,) and t.dtype == torch.long for t in out.values())
    for e, c, d in product(('E0', 'E1'), ('C0', 'C1'), ('D0', 'D1')):
        expected = models[d](models[c](models[e](test['x']))).argmax(1)
        assert torch.equal(out[f'{e}/{c}/{d}'], expected)
    for c in ('C0', 'C1'):
        shifted = out[f'E0/{c}/D0'].roll(1)
        assert torch.equal(out[f'shuffle_pair/{c}/D0'], shifted)
        assert torch.equal(out[f'E0/{c}/shuffle_answer/D0'], shifted)
        clean = models['D0'](models[c](test['pair'])).argmax(1)
        assert torch.equal(out[f'oracle_pair/{c}/D0'], clean)
        assert torch.equal(out[f'oracle_pair/{c}/nearest'], clean)
        assert not out[f'zero_pair/{c}/D0'].any()
    assert torch.equal(out['oracle_answer/D0'], batch['y'][:64])
    assert not out['zero_answer/D0'].any()
