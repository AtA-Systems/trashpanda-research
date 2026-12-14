"""Experiment 6: transfer between independently learned codes on unpaired meanings."""
import random

import torch
from torch import nn
from torch.nn import functional as F

from scripts import interchangeable_bits as bits

DESIGN = dict(
    task='Exact ID 8*first + second, ordered factors in 0..7. Both domains learn all 64 IDs.',
    sensory='Concatenate two rows of the domain bits.book; add sum of four independent '
            'uniform integers in [-3,3] / 64 per coordinate (Python random.Random.choices).',
    examples=dict(train=4096, validation=1024, test=4096),
    sampling='Equal counts shuffled with random.Random; test shares order across domains '
             'and uses only the 32 IDs withheld from alignment.',
    seeds=dict(base='600000 + 1000*replicate', model='base + domain index (A=0,B=1)',
               book='model + 10', train='model + 100', validation='model + 200',
               order='split seed; base + 300 for test', noise='split seed + 20; model + 320 for test',
               partition='base + 400', shuffled='base + 401'),
    model='32 -> 64 tanh -> 16 tanh -> linear 16; mean of two 8-class cross-entropies',
    training=dict(steps=1200, lr=.003, optimizer='AdamW', weight_decay=0, batch=128,
                  clip_norm=1, selection='first minimum validation loss every 100 steps',
                  batches='128 draws with replacement, random.Random(model seed * 1000003 + step)'),
    partition='Successive random.Random samples without replacement p,q of range(8); '
              'offset d then i: (p[i], q[(i+d)%8]); support d=0..3, heldout d=4..7.',
    directions=['AB', 'BA'], prefixes=[8, 16, 24, 32], ridge=.1,
    alignment='Fit clean hidden rows X -> Y on support prefix, no intercept, CPU float64 '
              'solve (X.T X + ridge I) W = X.T Y. Apply W in model precision before target head.',
    controls=dict(self='source head', raw='target head without alignment',
                  full='oracle ridge on all 64 clean IDs, including heldout',
                  shuffled='ridge on first 16, target rows deranged by random.Random rejection '
                           'sampling, same permutation in both directions',
                  ols16='CPU float64 Moore-Penrose pinv(X) @ Y on first 16, no ridge'))


def _base(seed):
    return 600000 + 1000 * seed


def specs(seed):
    return [dict(id=name, role='classifier', seed=_base(seed) + i, book_seed=_base(seed) + i + 10,
                 steps=DESIGN['training']['steps'], lr=DESIGN['training']['lr'])
            for i, name in enumerate('AB')]


def partition(seed):
    rng = random.Random(_base(seed) + 400)
    p, q = rng.sample(range(8), 8), rng.sample(range(8), 8)
    ids = [8 * p[i] + q[(i + d) % 8] for d in range(8) for i in range(8)]
    return ids[:32], ids[32:]


def prototypes(spec, ids):
    book = torch.tensor(bits.book(spec['book_seed']), dtype=torch.float32)
    ids = torch.as_tensor(ids, dtype=torch.long, device='cpu')
    return torch.cat((book[ids // 8], book[ids % 8]), dim=1)


def _labels(ids, split, seed):
    rows = list(ids) * (DESIGN['examples'][split] // len(ids))
    random.Random(seed).shuffle(rows)
    return torch.tensor(rows, dtype=torch.long)


def _view(spec, y, seed):
    rng = random.Random(seed)
    draws = rng.choices(range(-3, 4), k=len(y) * 32 * 4)
    noise = torch.tensor(draws).view(len(y), 32, 4).sum(-1)
    return prototypes(spec, y) + noise.float() / 64


def data(spec, split):
    seed = spec['seed'] + {'train': 100, 'validation': 200}[split]
    y = _labels(range(64), split, seed)
    return dict(x=_view(spec, y, seed + 20), y=y)


def test_data(seed):
    _, heldout = partition(seed)
    y = _labels(heldout, 'test', _base(seed) + 300)
    return dict(y=y, **{'x' + s['id']: _view(s, y, s['seed'] + 320) for s in specs(seed)})


class _Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 16), nn.Tanh())
        self.head = nn.Linear(16, 16)

    def forward(self, x):
        return self.head(self.features(x))


def model(spec):
    return _Classifier()


def loss(spec, pred, target):
    return (F.cross_entropy(pred[:, :8], target // 8) + F.cross_entropy(pred[:, 8:], target % 8)) / 2


def _decode(logits):
    return 8 * logits[:, :8].argmax(1) + logits[:, 8:].argmax(1)


def _derangement(seed):
    rng = random.Random(_base(seed) + 401)
    while True:
        order = rng.sample(range(16), 16)
        if all(i != j for i, j in enumerate(order)):
            return order


def _ridge(x, y):
    penalty = DESIGN['ridge'] * torch.eye(x.size(1), dtype=x.dtype)
    return torch.linalg.solve(x.T @ x + penalty, x.T @ y)


@torch.no_grad()
def evaluate(seed, models, test):
    def clean(ids):
        states = {}
        for spec in specs(seed):
            name = spec['id']
            inputs = prototypes(spec, ids).to(test['x' + name])
            states[name] = models[name].features(inputs).cpu().double()
        return states

    support, _ = partition(seed)
    paired = clean(support)
    oracle = clean(range(64))
    wrong = _derangement(seed)
    predictions = {}
    for src, dst in DESIGN['directions']:
        prefix = src + dst + '/'
        z = models[src].features(test['x' + src])
        head = models[dst].head
        predictions[prefix + 'self'] = _decode(models[src].head(z))
        predictions[prefix + 'raw'] = _decode(head(z))
        x, y = paired[src], paired[dst]
        maps = {f'k{k}': _ridge(x[:k], y[:k]) for k in DESIGN['prefixes']}
        maps['full'] = _ridge(oracle[src], oracle[dst])
        maps['shuffled'] = _ridge(x[:16], y[wrong])
        maps['ols16'] = torch.linalg.pinv(x[:16]) @ y[:16]
        for condition, weight in maps.items():
            predictions[prefix + condition] = _decode(head(z @ weight.to(z)))
    return predictions
