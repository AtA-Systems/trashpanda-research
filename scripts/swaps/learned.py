"""Experiment 5: replace a hand-specified codebook with frozen learned features."""
import torch
from torch import nn
from torch.nn import functional as F

from scripts import interchangeable_bits as bits

REFERENCE = 'fixed/fixed'
DESIGN = dict(
    question='Can independently optimized partners use a shared learned interface?',
    primary=['A1/A1', 'A1/A2', 'A2/A1', 'A2/A2', 'B/B'],
    comparison='Independent value classifiers A and B define two frozen latent dictionaries. '
               'Contrast shared vs fixed anchors and matched vs crossed dictionaries.',
    alignment='Minimum-norm linear map from 8 ordered source prototypes to target prototypes. '
              'Uses all value identities, never test cases or task outcomes.',
    task='Balanced noisy pair comparison, 8 familiar values; 2 x 16 FP32 wire.',
    splits='Independent teacher data; matched endpoint seeds and observations across dictionaries.')


def specs(seed):
    base = 500000 + seed * 1000
    result = []
    for name, offset in [('A', 0), ('B', 1)]:
        result.append(dict(id='teacher' + name, role='teacher', seed=base + offset,
                           steps=400, lr=.003, basis=name))
    for name in ['fixed', 'A1', 'A2', 'B']:
        for role, offset, steps in [('encoder', 20, 800), ('decoder', 40, 1200)]:
            result.append(dict(id=role[0] + name, role=role, steps=steps, lr=.003,
                               seed=base + offset + int(name == 'A2'),
                               basis='A' if name.startswith('A') else name))
    return result


def data(spec, split):
    role = spec['role']
    train = split == 'train'
    d = bits.make_data('encoder' if role == 'teacher' else role,
                       spec['seed'] + (100 if train else 200), 2048 if train else 512)
    if role == 'teacher':
        return dict(x=d['x'].flatten(0, 1), y=d['values'].flatten())
    if role == 'encoder':
        return dict(x=d['x'], y=d['values'])
    # Keep exactly the same jitter realizations across all dictionary conditions.
    return dict(x=d['x'] - d['z'], y=d['y'], values=d['values'])


def model(spec):
    if spec['role'] == 'teacher':
        return nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 16), nn.Tanh(),
                             nn.Linear(16, 8))
    return bits.model(dict(spec, width=64), 'cpu')


def loss(spec, prediction, target):
    if spec['role'] == 'encoder':
        return F.mse_loss(prediction, target)
    return F.cross_entropy(prediction, target)


@torch.no_grad()
def dictionary(basis, models, device):
    if basis == 'fixed':
        return torch.tensor(bits.anchors('shared'), device=device)
    teacher = models['teacher' + basis]
    prototypes = torch.tensor(bits.book(17), device=device)
    return F.normalize(teacher[:-1](prototypes), dim=-1)


@torch.no_grad()
def prepare(spec, batch, models):
    if spec['role'] == 'teacher':
        return batch
    table = dictionary(spec['basis'], models, batch['x'].device)
    if spec['role'] == 'encoder':
        return dict(x=batch['x'], y=table[batch['y']])
    return dict(x=table[batch['values']] + batch['x'], y=batch['y'])


def test_data(seed):
    return bits.make_data('test', 500800 + seed * 1000, 4096)


def alignment(source, target):
    # Small CPU double precision SVD, independent of end-to-end task accuracy.
    matrix = torch.linalg.pinv(source.cpu().double()) @ target.cpu().double()
    return matrix.to(source)


def evaluate(seed, models, test):
    names = ['fixed', 'A1', 'A2', 'B']
    wire = {name: models['e' + name](test['x']) for name in names}
    tables = {key: dictionary(key, models, test['x'].device) for key in ['A', 'B']}
    predictions = {}
    for e in names:
        for d in names:
            predictions[e + '/' + d] = models['d' + d](wire[e]).argmax(-1)
    for a, b in [('A', 'B'), ('B', 'A')]:
        e, d = ('A1', 'B') if a == 'A' else ('B', 'A1')
        corrected = wire[e] @ alignment(tables[a], tables[b])
        predictions['aligned-' + e + '/' + d] = models['d' + d](corrected).argmax(-1)
    for basis, d in [('A', 'A1'), ('B', 'B')]:
        predictions['oracle-' + basis] = models['d' + d](tables[basis][test['values']]).argmax(-1)
    order = torch.randperm(len(test['x']), generator=torch.Generator().manual_seed(55100 + seed))
    predictions['shuffled-A'] = models['dA1'](wire['A1'][order]).argmax(-1)
    predictions['zero-A'] = models['dA1'](torch.zeros_like(wire['A1'])).argmax(-1)
    return predictions
