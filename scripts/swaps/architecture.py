"""Experiment 2: swap architectures across the shared comparison wire."""
import random

import torch
from torch import nn
from torch.nn import functional as F

from scripts import interchangeable_bits as bits


FAMILIES = ('mlp', 'residual', 'transformer')
REFERENCE = 'mlp/mlp'
DESIGN = dict(
    task='Experiment 1 noisy ordered pair comparison, balanced less/equal/greater',
    wire=bits.contract('shared'), families=list(FAMILIES),
    hypothesis='Shared anchors preserve accuracy across architecture swaps.',
    reference=REFERENCE,
    primary=['residual/mlp', 'transformer/mlp', 'mlp/residual', 'mlp/transformer'],
    comparison='Paired accuracy deltas vs reference; full encoder/decoder cross secondary.',
    protocol='Independent anchor MSE and noisy-anchor CE, matched streams within role, '
             'earliest minimum validation loss every 100 steps; no partner adaptation.',
    controls='Canonical anchors, shuffled and zero MLP wires per decoder; reference reload sham.',
    scope='Fresh noise, not unseen semantics; approximate parameter not compute matching.',
)


def _base(seed):
    return 210000 + 10 * seed


def specs(seed: int):
    base = _base(seed)
    return [dict(id=f'{role}_{family}', role=role, family=family, basis='shared',
                 seed=base + i, train_seed=base + 2 + 2*i, validation_seed=base + 3 + 2*i,
                 steps=steps, lr=.003, width=24 if family == 'transformer' else 64)
            for i, (role, steps) in enumerate((('encoder', 800), ('decoder', 1200)))
            for family in FAMILIES]


def data(spec, split: str):
    count = {'train': 2048, 'validation': 512}[split]
    batch = bits.make_data(spec['role'], spec[split + '_seed'], count, spec['basis'])
    return dict(x=batch['x'], y=batch['z' if spec['role'] == 'encoder' else 'y'])


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, width)

    def forward(self, x):
        return x + self.linear(x).tanh()


class _Transformer(nn.Module):
    def __init__(self, width, encoder):
        super().__init__()
        self.project = nn.Linear(16, width)
        self.position = nn.Parameter(torch.randn(2, width) * .02)
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 60),
                                nn.GELU(), nn.Linear(60, width))
        self.norm = nn.LayerNorm(width)
        self.head = (nn.Linear(width, 16) if encoder else
                     nn.Sequential(nn.Flatten(1), nn.Linear(2 * width, 3)))

    def forward(self, x):
        h = self.project(x) + self.position
        batch, slots, width = h.shape
        q, k, v = self.qkv(h).reshape(batch, slots, 3, 4, width // 4).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -.5)
        context = scores.softmax(-1) @ v
        h = h + self.mix(context.transpose(1, 2).reshape_as(h))
        return self.head(self.norm(h + self.ff(h)))


def model(spec):
    encoder = spec['role'] == 'encoder'
    width = spec['width']
    if spec['family'] == 'transformer':
        return _Transformer(width, encoder)
    layers = [] if encoder else [nn.Flatten(1)]
    layers.extend([nn.Linear(16 if encoder else 32, width), nn.Tanh()])
    if spec['family'] == 'residual':
        layers.append(_Residual(width))
    else:
        layers.extend([nn.Linear(width, width), nn.Tanh()])
    return nn.Sequential(*layers, nn.Linear(width, 16 if encoder else 3))


def loss(spec, prediction, target):
    objective = F.mse_loss if spec['role'] == 'encoder' else F.cross_entropy
    return objective(prediction, target)


def test_data(seed: int):
    batch = bits.make_data('test', _base(seed) + 6, 4096)
    return {k: batch[k] for k in ('x', 'y', 'z')}


def evaluate(seed: int, models: dict, test: dict):
    x = test['x']
    wires = {f: models['encoder_' + f](x) for f in FAMILIES}
    reference = wires['mlp']
    order = list(range(len(x)))
    random.Random(_base(seed) + 7).shuffle(order)
    wires.update(canonical=test['z'], shuffled=reference[order], zero=torch.zeros_like(reference))
    predictions = {}
    for family in FAMILIES:
        decoder = models['decoder_' + family]
        for name, wire in wires.items():
            predictions[f'{name}/{family}'] = decoder(wire).argmax(-1)

    with torch.random.fork_rng(devices=[]):
        sham = model(specs(seed)[0]).to(x.device).eval()
    sham.load_state_dict(models['encoder_mlp'].state_dict())
    reloaded = sham(x)
    predictions['sham'] = models['decoder_mlp'](reloaded).argmax(-1)
    if not torch.equal(reference, reloaded) or not torch.equal(predictions[REFERENCE], predictions['sham']):
        raise ValueError('Reference changed after sham reload')
    return predictions
