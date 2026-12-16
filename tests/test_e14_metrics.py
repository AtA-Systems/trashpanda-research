import json
import random
from statistics import mean

import pytest
import torch

from scripts import d13_data, e14_lm, e14_mod, e14_validation, role_data
from scripts.e14_metrics import evaluate
from scripts.e14_profile import ROUTES
from trashpanda.cognition import tasks


@pytest.fixture(scope='module')
def validation():
    rng = random.Random(14812)
    return {g: [role_data.intervene(rng, role_data.sample(rng, g, False))
                for _ in range(128)] for g in d13_data.GROUPS}


@pytest.mark.parametrize('arm,size', [('prefix', 16), ('S', 64), ('M+', 16)])
def test_validation(arm, size, validation, monkeypatch):
    api = e14_lm if arm == 'M+' else e14_mod
    model = api.build(arm, 14813, 'cpu', batch_size=size)
    next(model.children()).eval()
    modes = [m.training for m in model.modules()]
    calls = []

    def generate(m, rows, batch, *, optimized):
        assert batch == 512 and len(rows) == 2048
        assert not torch.is_grad_enabled() and not any(x.training for x in m.modules())
        calls.append(optimized)
        gold = [tasks.execute(t)[0] for t in rows]
        outputs = {}
        for src, dst in ROUTES:
            out = [(d13_data.answer(symbol, dst), False) for symbol in gold]
            # Early world 0: semantic success without form, then exhausted edit.
            out[512] = (gold[512], False)
            out[514] = (out[514][0], True)
            # Late last world: canonical but incorrect B in just one direction.
            if (src, dst) == ('en', 'es'):
                out[1533] = out[1532]
            outputs[src, dst] = out
        return outputs

    monkeypatch.setattr(e14_validation, 'generate', generate)
    result = evaluate(model, dict(reversed(validation.items())), parity=True)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    fixture = [row for i in range(size // 8) for g in d13_data.GROUPS
               for row in validation[g][i][:2]]
    with torch.no_grad():
        expected = mean(api.loss(model.eval(), arm, fixture, *r).item() for r in ROUTES)
    assert result['loss'] == pytest.approx(expected)
    if arm == 'prefix':
        assert not calls and not result['cells']
        assert result['paired'] is result['all_four'] is None
        return
    assert calls == [True, False]
    assert (result['paired'], result['all_four']) == (1023, 1019)
    for group in d13_data.GROUPS:
        for src, dst in ROUTES:
            cell = result['cells'][group][f'{src}-{dst}']
            assert cell['form'] == (510 if group == 'early' else 512)
            assert cell['exhausted'] == int(group == 'early')
            assert cell['a_relevant'] == (127 if group == 'early' else 128)
            assert cell['a_irrelevant'] == 128
            mask = (1 << 128) - 1
            if (group, src, dst) == ('late', 'en', 'es'):
                mask ^= 1 << 127
            assert int(cell['bits']['paired'], 16) == mask
            assert int(cell['bits']['all_four'], 16) == mask - int(group == 'early')


def test_parity_checks_exhaustion_and_restores_modes(validation, monkeypatch):
    model = e14_lm.build('M', 14814, 'cpu', batch_size=64).eval()
    next(model.children()).train()
    modes = [m.training for m in model.modules()]

    def generate(m, rows, batch, *, optimized):
        return {route: [('', optimized)] * len(rows) for route in ROUTES}

    monkeypatch.setattr(e14_validation, 'generate', generate)
    with pytest.raises(AssertionError, match='parity'):
        evaluate(model, validation, parity=True)
    assert [m.training for m in model.modules()] == modes
    with pytest.raises(ValueError, match='quartets'):
        evaluate(model, dict(validation, early=validation['early'][:-1]))
