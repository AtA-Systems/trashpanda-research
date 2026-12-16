"""14D non-test fixtures only: routing, identity swaps and rollback."""
from collections import Counter
from copy import deepcopy
import json
import random

import pytest
import torch

from scripts import d13_data, e14_mod, e14_scoring, e14_swap, role_data
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Decoded
from trashpanda.cognition.training import weight_hash


@pytest.fixture
def fixture(monkeypatch):
    model = e14_mod.build('S', 191, 'cpu')
    prefix = e14_mod.build('prefix', 191, 'cpu').eval()
    model.encoder_en.eval()
    parts = {(role, lang): deepcopy(model.get_submodule(f'{role}_{lang}'))
             for role in ('encoder', 'decoder') for lang in ('en', 'es')}
    rng = random.Random(184)
    monkeypatch.setattr(e14_scoring, 'WORLDS', 1)
    monkeypatch.setattr(e14_scoring, 'GROUPS', ('early',))
    quartet = role_data.intervene(rng, role_data.sample(rng, 'early', False))
    panel = dict(worlds={'early': [quartet]}, exposures={'early': {}})
    return model, prefix, parts, panel


def test_identity_swaps_and_rollback(fixture):
    model, prefix, parts, panel = fixture
    expected = e14_scoring.score(model, panel)['cells']['early']
    before = list(model.modules())
    modes = [m.training for m in before]
    result = json.loads(json.dumps(e14_swap.score(*fixture)))
    cells = result['cells']['early']
    assert len(cells) == 17
    for direction, cell in expected.items():
        assert cells['encoder-' + direction] == cells['decoder-' + direction] == cell
    for lang in ('en', 'es'):
        assert cells[f'fresh-{lang}-original'] == cells[f'incumbent-{lang}-original']
        assert cells[f'structured-fresh-{lang}'] == cells[f'structured-incumbent-{lang}']
    assert list(model.modules()) == before and [m.training for m in before] == modes
    assert not prefix.training and result['partner_hashes']['core'] == weight_hash(prefix.core)


def test_active_routes_and_masks(fixture, monkeypatch):
    model, prefix, parts, panel = fixture
    gold = [tasks.execute(t)[0] for t in panel['worlds']['early'][0]]
    calls = []
    sources = []
    original_inputs = model.anchor.inputs

    def structured(fields):
        sources.append('structured')
        return original_inputs(fields)

    def decoder(name):
        def decode(answer):
            assert not torch.is_grad_enabled()
            ideal = len(answer.valid) == 16
            calls.append(('ideal' if ideal else sources[-1], name))
            symbols = d13_data.SYMBOLS if ideal else gold
            texts = list(symbols) if name == 'original' else [d13_data.answer(s, name[-2:]) for s in symbols]
            if not ideal:
                texts[2] = 'extra ' + texts[2]
            return [Decoded(t, i == 3 and (not ideal or name == 'fresh-es')) for i, t in enumerate(texts)]
        return decode

    monkeypatch.setattr(model.anchor, 'inputs', structured)
    monkeypatch.setattr(prefix.reference, 'decode', decoder('original'))
    for (role, lang), fresh in parts.items():
        for version, part in [('fresh', fresh), ('incumbent', model.get_submodule(f'{role}_{lang}'))]:
            name = f'{version}-{lang}'
            if role == 'encoder':
                part.register_forward_pre_hook(lambda m, args, n=name: sources.append(n))
            else:
                monkeypatch.setattr(part, 'decode', decoder(name))
    result = e14_swap.score(*fixture)
    expected = [('structured', 'original'), ('ideal', 'original')]
    for lang in ('en', 'es'):
        for version in ('fresh', 'incumbent'):
            name = f'{version}-{lang}'
            expected.extend([('ideal', name), ('structured', name), (name, 'original')])
        for dst in ('en', 'es'):
            expected.extend([(f'fresh-{lang}', f'incumbent-{dst}'), (f'incumbent-{lang}', f'fresh-{dst}')])
    assert Counter(calls) == Counter(expected)
    assert len(sources) == 5
    for name, cal in result['calibration'].items():
        assert cal['correct'] == cal['form'] == (15 if name == 'fresh-es' else 16)
        assert cal['exhausted_bits'] == ('0008' if name == 'fresh-es' else '0000')
    for key, cell in result['cells']['early'].items():
        assert cell['paired'] == 1 and cell['all_four'] == 0
        assert cell['relevant'] == int(not key.endswith('original'))
        assert cell['form'] == 2 and cell['exhausted'] == 1
        assert cell['form_bits']['a'] == cell['exhausted_bits']['irrelevant'] == f'{1:064x}'


def test_fail_closed_and_exception_rollback(fixture, monkeypatch):
    model, prefix, parts, panel = fixture
    key = ('encoder', 'en')
    with pytest.raises(ValueError, match='Aliased'):
        e14_swap.score(model, prefix, {**parts, key: model.encoder_en}, panel)
    with pytest.raises(ValueError, match='tokenizer'):
        e14_swap.score(model, prefix, {**parts, key: deepcopy(model.encoder_es)}, panel)
    before = list(model.modules())
    modes = [m.training for m in before]

    def fail(*args):
        raise ArithmeticError('synthetic failure')

    monkeypatch.setattr(parts[key], 'forward', fail)
    with pytest.raises(ArithmeticError):
        e14_swap.score(*fixture)
    assert list(model.modules()) == before and [m.training for m in before] == modes
    assert not prefix.training and not parts[key].training

    def mutate(*args):
        next(model.decoder_en.parameters()).add_(1)
        fail()

    monkeypatch.setattr(parts[key], 'forward', mutate)
    with pytest.raises(RuntimeError, match='changed a partner'):
        e14_swap.score(*fixture)
