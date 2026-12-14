"""Experiment 3: replace an independently trained latent comparison core."""
import random

import torch
from torch import nn
from torch.nn import functional as F

from scripts import interchangeable_bits as bits

REFERENCE = 'E0/C0/D0'
DESIGN = {
    'task': 'Compare two noisy values 0..7 (less/equal/greater); all pairs allowed in every split',
    'reference': REFERENCE,
    'primary': 'Paired accuracy delta E0/C1/D0 minus E0/C0/D0 within replicate',
    'secondary': ['E1/C0/D0', 'E0/C0/D1', 'C1 minus C0 within each remaining E/D pair'],
    'matrix': 'All 2x2x2 assemblies; no partner selection or cross-task comparisons',
    'interfaces': ['bits shared ordered pair [2,16]', 'bits.book(59)[:3] answer [16]'],
    'training': ['slotwise sensory to pair MSE', 'jittered pair to answer MSE',
                 'jittered answer to class CE'],
    'protocol': 'Two independent 64x64 tanh fits per role; own validation loss only, earliest tie',
    'controls': 'Clean, zero and roll by one at each boundary; clean pairs to core to nearest anchor',
    'examples': {'train': 2048, 'validation': 512, 'test': 4096},
}


def _base(seed):
    return 300000 + 100 * seed


def specs(seed: int):
    result = []
    for role, steps in [('encoder', 800), ('core', 1200), ('decoder', 800)]:
        for i in range(2):
            result.append(dict(id=role[0].upper() + str(i), role=role,
                               seed=_base(seed) + len(result), steps=steps, lr=.003))
    return result


def _answers():
    return torch.tensor(bits.book(59)[:3], dtype=torch.float32)


def data(spec, split: str):
    seed = spec['seed'] + {'train': 10, 'validation': 20}[split]
    n = DESIGN['examples'][split]
    if spec['role'] == 'encoder':
        batch = bits.make_data('encoder', seed, n)
        return {'x': batch['x'], 'y': batch['z']}
    if spec['role'] == 'core':
        # The bits decoder sampler supplies jittered ordered pairs, not learned outputs.
        batch = bits.make_data('decoder', seed, n)
        return {'x': batch['x'], 'y': _answers()[batch['y']]}
    if spec['role'] != 'decoder':
        raise ValueError('Unknown role')
    rng = random.Random(seed)
    labels = [i % 3 for i in range(n)]
    rng.shuffle(labels)
    y = torch.tensor(labels, dtype=torch.long)
    jitter = [[(rng.randrange(-2, 3) + rng.randrange(-2, 3)) / 64 for _ in range(16)]
              for _ in labels]
    return {'x': _answers()[y] + torch.tensor(jitter, dtype=torch.float32), 'y': y}


def model(spec):
    role = spec['role']
    inputs, outputs = {'encoder': (16, 16), 'core': (32, 16), 'decoder': (16, 3)}[role]
    layers = [nn.Flatten(1)] if role == 'core' else []
    return nn.Sequential(*layers, nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


def loss(spec, prediction, target):
    if spec['role'] == 'decoder':
        return F.cross_entropy(prediction, target)
    return F.mse_loss(prediction, target)


def test_data(seed: int):
    batch = bits.make_data('test', _base(seed) + 30, DESIGN['examples']['test'])
    left, right = batch['values'].unbind(1)
    return dict(x=batch['x'], y=batch['y'], pair=batch['z'],
                answer=_answers()[(left - right).sign() + 1])


def evaluate(seed: int, models: dict, test: dict):
    def decode(answer, decoder='D0'):
        return models[decoder](answer).argmax(1)

    out = {}
    anchors = _answers().to(test['x'].device)
    for e in ('E0', 'E1'):
        pair = models[e](test['x'])
        for c in ('C0', 'C1'):
            core = models[c]
            answer = core(pair)
            for d in ('D0', 'D1'):
                out[f'{e}/{c}/{d}'] = decode(answer, d)
            if e == 'E0':
                clean = core(test['pair'])
                out[f'oracle_pair/{c}/D0'] = decode(clean)
                out[f'oracle_pair/{c}/nearest'] = (clean[:, None] - anchors).square().sum(2).argmin(1)
                out[f'zero_pair/{c}/D0'] = decode(core(torch.zeros_like(pair)))
                out[f'shuffle_pair/{c}/D0'] = decode(core(pair.roll(1, 0)))
                out[f'E0/{c}/shuffle_answer/D0'] = decode(answer.roll(1, 0))
    out['oracle_answer/D0'] = decode(test['answer'])
    out['zero_answer/D0'] = decode(torch.zeros_like(test['answer']))
    return out
