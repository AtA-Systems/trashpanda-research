"""Synthetic batch contracts; keep CPU graph execution at 64 or below."""
import random

import pytest
import torch

from scripts import e14_lm as lm, e14_mod as mod, role_data
from scripts.e14_sizes import SIZES


@pytest.fixture
def batch():
    rng = random.Random(71)
    return [t for group in role_data.GROUPS[:4] for _ in range(2)
            for t in role_data.sample(rng, group, False)]


@pytest.mark.parametrize('size', SIZES)
def test_explicit_size(size, batch):
    assert SIZES == (16, 64, 128, 256, 512)
    assert mod.build('J', 71, 'cpu', batch_size=size).config.batch == size
    assert lm.build('M', 71, 'cpu', batch_size=size).batch_size == size
    rows = batch * (size // 16)
    answers = lm.SYMBOLS * (size // 16)
    x, labels, markers = lm.encode(rows, answers, 'en', 'es', 'cpu', batch_size=size)
    assert x.shape == labels.shape == (size, 48)
    assert markers.shape == (size,)
    with pytest.raises(ValueError):
        lm.encode(rows, answers[:-1], 'en', 'es', 'cpu', batch_size=size)


@pytest.mark.parametrize('size', [0, 32, 64.0, 1024])
def test_unsupported_size(size):
    for module, arm in [(lm, 'M'), (mod, 'J')]:
        with pytest.raises(ValueError):
            module.build(arm, 71, 'cpu', batch_size=size)
    with pytest.raises(ValueError):
        lm.encode([None] * 32, [None] * 32, 'en', 'es', 'cpu', batch_size=size)


@pytest.mark.parametrize('module,arm', [(lm, 'M'), (lm, 'M+'), (mod, 'prefix'),
                                        (mod, 'S'), (mod, 'J'), (mod, 'J0')])
@torch.no_grad()
def test_larger_loss_and_strict_shape(module, arm, batch):
    default = module.build(arm, 71, 'cpu')
    with pytest.raises(ValueError):
        module.loss(default, arm, batch * 4, 'en', 'es')
    del default
    model = module.build(arm, 71, 'cpu', batch_size=64)
    with pytest.raises(ValueError):
        module.loss(model, arm, batch, 'en', 'es')
    value = module.loss(model, arm, batch * 4, 'en', 'es')
    assert value.ndim == 0 and torch.isfinite(value)
