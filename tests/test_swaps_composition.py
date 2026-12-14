import json
from collections import Counter
from itertools import product

import torch

from scripts.swaps import composition as c


def _recover(x, book):
    # Even worst-case noise cannot flip an anchor coordinate's sign.
    anchors = torch.tensor(c.bits.book(book))
    return (x.sign() @ anchors.T).argmax(-1)


def _check(values, group, cycles=None):
    entities = {(a, b) for a, b in product(range(8), repeat=2)
                if ((a - b) % 8 not in {0, 2, 3, 5}) == group}
    rows = [(tuple(v[:2]), tuple(v[2:])) for v in values.tolist()]
    for side in zip(*rows):
        assert Counter(side) == Counter({e: len(rows) // 32 for e in entities})
        for axis in zip(*side):
            assert Counter(axis) == Counter({i: len(rows) // 8 for i in range(8)})
    if cycles:
        assert Counter(rows) == Counter({p: cycles for p in product(entities, repeat=2)})
    else:
        assert len(set(rows)) == 512
    return set(rows)


def test_partitions_and_targets():
    t = c.test_data(0)
    assert t['group'].dtype == t['y'].dtype == torch.long
    assert t['group'].tolist() == [0] * 2048 + [1] * 2048
    v = _recover(t['x'], 17)
    assert torch.equal(t['z'], c._anchors(v, 31))
    assert t['y'].tolist() == [3 * ((a >= b) + (a > b)) + (m >= n) + (m > n)
                               for a, m, b, n in v.tolist()]
    seen = _check(v[:2048], 0, 2)
    unseen = _check(v[2048:], 1, 2)
    assert not {e for pair in seen for e in pair} & {e for pair in unseen for e in pair}
    assert t['y'][:2048].bincount().tolist() == t['y'][2048:].bincount().tolist()
    assert len(t['y'].unique()) == 9
    fingerprints = {row.numpy().tobytes() for row in t['x']}
    for spec in c.specs(0):
        encoder = spec['role'] == 'E'
        for split, cycles in [('train', 4), ('validation', None)]:
            batch = c.data(spec, split)
            assert set(batch) == {'x', 'y'}
            x = batch['x']
            assert x.shape == (4096 if cycles else 512, 4, 16)
            values = _recover(x, 17 if encoder else 31)
            assert _check(values, 0, cycles) <= seen
            expected = c._anchors(values, 31) if encoder else c._labels(values)
            assert torch.equal(batch['y'], expected)
            fresh = {row.numpy().tobytes() for row in x}
            assert len(fresh) == len(x) and fresh.isdisjoint(fingerprints)
            fingerprints.update(fresh)


def test_contract_and_controls():
    specs = c.specs(1)
    json.dumps([c.DESIGN, specs])
    assert len({s['seed'] for seed in (0, 1, 2, 97) for s in c.specs(seed)}) == 16
    models = {s['id']: c.model(s).eval() for s in specs}
    assert len(models) == 4
    assert sum(p.numel() for m in models.values() for p in m.parameters()) < 300000
    for s in specs:
        batch = c.data(s, 'validation')
        pred = models[s['id']](batch['x'][:8])
        loss = c.loss(s, pred, batch['y'][:8])
        assert loss.ndim == 0 and loss.isfinite()
        loss.backward()
    test = c.test_data(1)
    assert torch.equal(test['x'], c.test_data(1)['x'])
    assert not torch.equal(test['x'], c.test_data(2)['x'])
    with torch.no_grad():
        out = c.evaluate(1, models, {k: v for k, v in test.items() if k != 'y'})
        assert c.REFERENCE in out and len(out) == 12
        for p in out.values():
            assert p.dtype == torch.long and p.shape == (4096,)
        for d in ('D0', 'D1'):
            assert torch.equal(out['oracle_' + d], models[d](test['z']).argmax(1))
            assert out['zero_' + d].unique().numel() == 1
            for e in ('E0', 'E1'):
                key = e + '_' + d
                assert torch.equal(out[key], models[d](models[e](test['x'])).argmax(1))
                for g in (0, 1):
                    mask = test['group'] == g
                    assert torch.equal(out[key][mask].bincount(),
                                       out['shuffled_' + key][mask].bincount())


def test_shuffle_is_nontrivial_and_stratified():
    # A probe with disjoint predicted classes per group catches cross-group mixing.
    group = torch.arange(2).repeat_interleave(2048)
    ids = 4 * group + torch.arange(4096) % 4
    x = torch.nn.functional.one_hot(ids, 9).float()
    models = {s['id']: torch.nn.Identity() for s in c.specs(0)}
    out = c.evaluate(0, models, dict(x=x, z=x, group=group))
    shuffled = out['shuffled_' + c.REFERENCE]
    assert torch.equal(shuffled // 4, group)
    assert not torch.equal(shuffled, ids)
