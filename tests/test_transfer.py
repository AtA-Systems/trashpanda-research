import json
from collections import Counter

import torch
from torch.nn import functional as F

from scripts import interchangeable_bits as bits
from scripts.swaps import transfer as study


def test_partition_is_disjoint_and_prefix_balanced():
    for seed in (0, 1, 17):
        support, heldout = study.partition(seed)
        assert (support, heldout) == study.partition(seed)
        assert (support, heldout) != study.partition(seed + 1)
        assert sorted(support + heldout) == list(range(64))
        for rows in (support, heldout):
            assert len(rows) == 32
            for k in (8, 16, 24, 32):
                expected = Counter({v: k // 8 for v in range(8)})
                assert Counter(i // 8 for i in rows[:k]) == expected
                assert Counter(i % 8 for i in rows[:k]) == expected


def _noise(spec, x, y):
    assert x.device.type == y.device.type == 'cpu'
    assert x.shape == (len(y), 32) and x.dtype == torch.float32
    assert y.ndim == 1 and y.dtype == torch.long
    delta = (x - study.prototypes(spec, y)) * 64
    assert torch.equal(delta, delta.round()) and delta.abs().max() <= 12
    assert delta.any(dim=1).all()
    return delta


def test_independent_domains_train_on_all_ids_but_test_only_on_unpaired_ids():
    assert json.loads(json.dumps(study.DESIGN)) == study.DESIGN
    a, b = study.specs(7)
    assert (a['id'], b['id']) == ('A', 'B')
    assert a['seed'] != b['seed'] and a['book_seed'] != b['book_seed']
    test = study.test_data(7)
    assert set(test) == {'xA', 'xB', 'y'}
    _, heldout = study.partition(7)
    assert Counter(test['y'].tolist()) == Counter({i: 128 for i in heldout})
    noises = []
    for spec in (a, b):
        assert spec['steps'] == 1200 and spec['lr'] == .003
        book = torch.tensor(bits.book(spec['book_seed']))
        assert torch.equal(study.prototypes(spec, [13]), torch.cat((book[1], book[5]))[None])
        for split, n in [('train', 4096), ('validation', 1024)]:
            batch = study.data(spec, split)
            assert set(batch) == {'x', 'y'}
            assert torch.equal(batch['y'].bincount(), torch.full((64,), n // 64))
            noises.append(_noise(spec, batch['x'], batch['y'])[:1024])
        noises.append(_noise(spec, test['x' + spec['id']], test['y'])[:1024])
    for i, noise in enumerate(noises):
        assert all(not torch.equal(noise, other) for other in noises[:i])


def test_factor_classifier():
    spec = study.specs(0)[0]
    net = study.model(spec)
    x = study.prototypes(spec, range(64))
    y = torch.arange(64)
    pred = net(x)
    assert pred.shape == (64, 16)
    torch.testing.assert_close(pred, net.head(net.features(x)))
    expected = F.cross_entropy(pred.reshape(-1, 8), torch.stack((y // 8, y % 8), 1).flatten())
    torch.testing.assert_close(study.loss(spec, pred, y), expected)


@torch.no_grad()
def test_evaluate_without_labels_and_verify_directional_fits():
    seed = 5
    specs = {s['id']: s for s in study.specs(seed)}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        models = {name: study.model(s).eval() for name, s in specs.items()}
    test = study.test_data(seed)
    del test['y']
    out = study.evaluate(seed, models, test)
    conditions = ('self', 'raw', 'k8', 'k16', 'k24', 'k32', 'full', 'shuffled', 'ols16')
    assert set(out) == {f'{d}/{c}' for d in ('AB', 'BA') for c in conditions}
    for ids in out.values():
        assert ids.shape == (4096,) and ids.dtype == torch.long
        assert ids.min() >= 0 and ids.max() < 64

    support, _ = study.partition(seed)
    wrong = study._derangement(seed)
    assert wrong == study._derangement(seed) and sorted(wrong) == list(range(16))
    assert all(i != j for i, j in enumerate(wrong))

    def decode(logits):
        factors = logits.reshape(-1, 2, 8).argmax(-1)
        return factors @ torch.tensor([8, 1])

    for src, dst in ('AB', 'BA'):
        source, target = models[src], models[dst]
        z = source.features(test['x' + src])
        prefix = src + dst + '/'
        assert torch.equal(out[prefix + 'self'], decode(source.head(z)))
        assert torch.equal(out[prefix + 'raw'], decode(target.head(z)))
        for condition in conditions[2:]:
            k = int(condition[1:]) if condition.startswith('k') else 16
            ids = list(range(64)) if condition == 'full' else support[:k]
            partners = [ids[i] for i in wrong] if condition == 'shuffled' else ids
            x = source.features(study.prototypes(specs[src], ids)).double()
            y = target.features(study.prototypes(specs[dst], partners)).double()
            if condition == 'ols16':
                weight = torch.linalg.pinv(x) @ y
            else:
                weight = torch.linalg.solve(x.T @ x + .1 * torch.eye(16, dtype=torch.double), x.T @ y)
            expected = decode(target.head(z @ weight.float()))
            assert torch.equal(out[prefix + condition], expected)
