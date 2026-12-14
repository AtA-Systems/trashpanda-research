"""Joint height and mass relations under entity-level holdout."""
import random
from collections import Counter
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from scripts import interchangeable_bits as bits

REFERENCE = 'E0_D0'
DESIGN = dict(
    task='Joint A vs B comparisons: 3 * height relation + mass relation (<,=,>)',
    slots=['A.height', 'A.mass', 'B.height', 'B.mass'], ranks=8,
    seen_height_minus_mass_mod8=[0, 2, 3, 5],
    groups=['seen entities, fresh noise', 'both entities withheld from train and validation'],
    sampling='4 exhaustive train cycles, 16 validation offsets, 2 exhaustive test cycles per group',
    wire='slot MLP from book 17 to book 31; independent flat scene MLP on noisy anchors',
    primary='Exact joint accuracy of all 2x2 swaps by group vs reference and seen vs unseen',
    controls=['clean oracle', 'within-group message shuffle', 'zero message'],
    protocol='docs/experiments/swaps-composition.md',
)


def specs(seed):
    return [dict(id=role + str(i), seed=410000 + 100 * seed + 10 * j + i,
                 role=role, width=width, steps=1000, lr=0.003)
            for j, role in enumerate(('E', 'D')) for i, width in enumerate((64, 96))]


def _entities(group):
    offsets = DESIGN['seen_height_minus_mass_mod8']
    return [(h, m) for h, m in product(range(8), repeat=2)
            if int((h - m) % 8 not in offsets) == group]


def _scenes(rng, split, group=0):
    entities = _entities(group)
    if split == 'validation':
        rng.shuffle(entities)
        offsets = [0] + rng.sample(range(1, 32), 15)
        rows = [a + entities[(i + k) % 32] for i, a in enumerate(entities) for k in offsets]
    else:
        rows = [a + b for a in entities for b in entities] * {'train': 4, 'test': 2}[split]
    rng.shuffle(rows)
    expected = Counter({e: len(rows) // 32 for e in entities})
    for start in (0, 2):
        if Counter(row[start:start + 2] for row in rows) != expected:
            raise ValueError('Invalid entity partition or position coverage')
    return torch.tensor(rows, dtype=torch.long)


def _labels(values):
    rel = (values[:, :2] - values[:, 2:]).sign() + 1
    return 3 * rel[:, 0] + rel[:, 1]


def _anchors(values, book):
    return torch.tensor(bits.book(book), dtype=torch.float32)[values]


def _noisy(rng, clean, radius, draws):
    noise = [sum(rng.choices(range(-radius, radius + 1), k=draws))
             for _ in range(clean.numel())]
    return clean + torch.tensor(noise, dtype=torch.float32).view_as(clean) / 64


def data(spec, split):
    rng = random.Random(spec['seed'] + {'train': 2, 'validation': 4}[split])
    v = _scenes(rng, split)
    z = _anchors(v, 31)
    if spec['role'] == 'E':
        return dict(x=_noisy(rng, _anchors(v, 17), 3, 4), y=z)
    return dict(x=_noisy(rng, z, 2, 2), y=_labels(v))


def model(spec):
    encoder = spec['role'] == 'E'
    w = spec['width']
    return nn.Sequential(nn.Identity() if encoder else nn.Flatten(),
                         nn.Linear(16 if encoder else 64, w), nn.Tanh(),
                         nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 16 if encoder else 9))


def loss(spec, prediction, target):
    return (F.mse_loss if spec['role'] == 'E' else F.cross_entropy)(prediction, target)


def test_data(seed):
    rng = random.Random(410020 + 100 * seed)
    seen, unseen = [_scenes(rng, 'test', g) for g in (0, 1)]
    if not torch.equal(_labels(seen).bincount(), _labels(unseen).bincount()):
        raise ValueError('Unmatched joint relation counts')
    v = torch.cat((seen, unseen))
    return dict(x=_noisy(rng, _anchors(v, 17), 3, 4), z=_anchors(v, 31),
                y=_labels(v), group=torch.arange(2).repeat_interleave(2048))


def evaluate(seed, models, test):
    rng = random.Random(410021 + 100 * seed)
    order = list(range(len(test['group'])))
    groups = test['group'].tolist()
    for g in (0, 1):
        indices = [i for i, group in enumerate(groups) if group == g]
        for dst, src in zip(indices, rng.sample(indices, len(indices))):
            order[dst] = src
    order = torch.tensor(order, device=test['x'].device)
    messages = {e: models[e](test['x']) for e in ('E0', 'E1')}
    out = {}
    for d in ('D0', 'D1'):
        reader = models[d]
        out['oracle_' + d] = reader(test['z']).argmax(1)
        out['zero_' + d] = reader(torch.zeros_like(test['z'])).argmax(1)
        for e, z in messages.items():
            key = e + '_' + d
            out[key] = reader(z).argmax(1)
            out['shuffled_' + key] = reader(z[order]).argmax(1)
    return out
