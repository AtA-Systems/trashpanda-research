"""CPU-only 14F scoring fixtures. No reservation, checkpoints or data loaders."""
from collections import Counter
from copy import deepcopy
import random

import pytest
import torch

from scripts import d13_data, e14_mod, e14_swap, role_data
from scripts import e14f_score as scoring
from trashpanda.cognition.training import weight_hash


@pytest.fixture
def fixture(monkeypatch):
    # Real forward passes on four tiny non-test fixtures, not an evaluation panel.
    rng = random.Random(498)
    groups = {}
    for task in ('one', 'early', 'late', 'variables'):
        pair = role_data.sample(rng, task, False)
        groups[task] = [tuple(pair if task == 'one' else role_data.intervene(rng, pair))]
    monkeypatch.setattr(scoring, '_WORLDS', 1)
    model = e14_mod.build('S', 498, 'cpu')
    prefix = e14_mod.build('prefix', 498, 'cpu').eval()
    model.encoder_en.eval()
    parts = {(role, lang): deepcopy(model.get_submodule(f'{role}_{lang}'))
             for role in ('encoder', 'decoder') for lang in ('en', 'es')}
    return model, prefix, parts, groups


def _state(*roots):
    return [(m, m.training, tuple(m._forward_hooks)) for root in roots for m in root.modules()]


def test_scopes_routes_calibration_and_identity_swaps(fixture, monkeypatch):
    model, prefix, parts, groups = fixture
    roots = model, prefix, *parts.values()
    calls = []
    for name, decoder in [('original', prefix.reference), ('fresh-en', parts['decoder', 'en']),
                          ('fresh-es', parts['decoder', 'es']), ('incumbent-en', model.decoder_en),
                          ('incumbent-es', model.decoder_es)]:
        def track(answer, decode=decoder.decode, key=name):
            assert torch.is_inference_mode_enabled()
            calls.append((key, len(answer.valid)))
            return decode(answer)
        monkeypatch.setattr(decoder, 'decode', track)
    before = _state(*roots)
    rng = torch.get_rng_state()
    main = scoring.score('main', model, None, {}, groups)
    assert _state(*roots) == before
    replacement = scoring.score('replacement', *fixture)
    assert _state(*roots) == before and torch.equal(torch.get_rng_state(), rng)
    assert set(main) == set(replacement) == {'routes', 'calibration', 'cells', 'partner_hashes', 'after_hashes'}
    assert main['routes'] == {f'{a}-{b}': dict(encoder=f'incumbent-{a}', decoder=f'incumbent-{b}')
                              for a in ('en', 'es') for b in ('en', 'es')}
    assert replacement['routes'] == e14_swap._routes()
    assert set(main['calibration']) == {'incumbent-en', 'incumbent-es'}
    assert set(replacement['calibration']) == {'fresh-en', 'fresh-es', 'original'}
    assert Counter(k for k, n in calls if n == 16) == Counter([*main['calibration'], *replacement['calibration']])
    assert Counter(n for _, n in calls if n != 16) == {2: 21, 4: 63}
    for lang in ('en', 'es'):
        cal = main['calibration']['incumbent-' + lang]
        assert cal == replacement['calibration']['fresh-' + lang]
        assert set(cal) == {'correct', 'form', 'exhausted', 'bits', 'form_bits', 'exhausted_bits'}
        for field, key in [('correct', 'bits'), ('form', 'form_bits'), ('exhausted', 'exhausted_bits')]:
            assert len(cal[key]) == 4 and cal[field] == int(cal[key], 16).bit_count()
    hashes = dict(core=weight_hash(model.core), anchor=weight_hash(model.anchor))
    for role, lang in parts:
        key = f'{role}-incumbent-{lang}'
        hashes[key] = weight_hash(model.get_submodule(f'{role}_{lang}'))
        hashes[key + '-tokenizer'] = d13_data.tokenizer(lang).identity
    assert main['after_hashes'] == main['partner_hashes'] == hashes
    expected = e14_swap._partners(model, prefix, parts)[1]
    assert replacement['after_hashes'] == replacement['partner_hashes'] == expected
    assert main['after_hashes'] is not main['partner_hashes']
    for task in groups:
        extra = replacement['cells'][task]
        assert set(extra) == set(replacement['routes'])
        assert set(main['cells'][task]) == set(main['routes'])
        for path, cell in main['cells'][task].items():
            assert cell == extra['encoder-' + path] == extra['decoder-' + path]
        for lang in ('en', 'es'):
            assert extra[f'fresh-{lang}-original'] == extra[f'incumbent-{lang}-original']
            assert extra[f'structured-fresh-{lang}'] == extra[f'structured-incumbent-{lang}']
        for cell in [*extra.values(), *main['cells'][task].values()]:
            assert ('all_four' in cell) == (task != 'one')
            assert len(cell['correct']) == (2 if task == 'one' else 4)


@pytest.mark.parametrize('arity', [2, 4])
def test_full_width_masks(arity):
    # Deliberately asymmetric across positions, the batch boundary and bit 255.
    gold = ['e0'] * (256 * arity)
    outputs = [('The destination is e0.', False)] * len(gold)
    outputs[0] = ('The destination is e1.', False)  # form only
    outputs[arity + 1] = ('El destino es e0.', False)  # meaning only
    outputs[127 * arity] = ('e0 and e0', False)
    outputs[255 * arity + 1] = ('The destination is e0.', True)
    full = (1 << 256) - 1
    correct = [full ^ 1 ^ (1 << 127), full ^ (1 << 255)]
    form = [full ^ (1 << 127), full ^ 2 ^ (1 << 255)]
    exhausted = [0, 1 << 255]
    paired = correct[0] & correct[1]
    expected = dict(paired=f'{paired:064x}')
    if arity == 4:
        outputs[512 + 2] = ('e1', False)
        outputs[254 * arity + 3] = ('e0', True)
        correct.extend([full ^ (1 << 128), full ^ (1 << 254)])
        form.extend(correct[2:])
        exhausted.extend([0, 1 << 254])
        expected['all_four'] = f'{paired & correct[2] & correct[3]:064x}'
    for key, channel in [('correct', correct), ('form', form), ('exhausted', exhausted)]:
        expected[key] = [f'{bitset:064x}' for bitset in channel]
    assert scoring._cell(outputs, gold, 'en', arity) == expected
    with pytest.raises(ValueError):
        scoring._cell(outputs[:-1], gold, 'en', arity)


def test_layout_and_scope_rejected_before_execution(fixture, monkeypatch):
    model, prefix, parts, groups = fixture
    with pytest.raises(ValueError, match='scope'):
        scoring.score('other', *fixture)
    for bad in [{}, {**groups, 'one': []}, {**groups, 'one': groups['late']},
                {**groups, 'variables': groups['one']}]:
        with pytest.raises(ValueError, match='arity'):
            scoring.score('main', model, None, {}, bad)
    for scope, p, c in [('main', prefix, {}), ('main', None, parts),
                        ('replacement', None, parts), ('replacement', prefix, {})]:
        with pytest.raises(ValueError, match='scope'):
            scoring.score(scope, model, p, c, groups)
    wrong = scoring.routes('replacement')
    wrong['encoder-en-es']['decoder'] = 'fresh-es'
    assert scoring.routes('replacement') == e14_swap._routes()
    monkeypatch.setattr(scoring, 'routes', lambda scope: wrong)
    with pytest.raises(ValueError, match='routes'):
        scoring.score('replacement', *fixture)


def test_role_tokenizer_alias_and_prefix_checks(fixture, monkeypatch):
    model, prefix, parts, groups = fixture
    key = 'encoder', 'en'
    for invalid, message in [(parts['decoder', 'en'], 'role'), (parts['encoder', 'es'], 'tokenizer'),
                             (model.encoder_en, 'Aliased')]:
        with pytest.raises(ValueError, match=message):
            scoring.score('replacement', model, prefix, {**parts, key: invalid}, groups)
    with monkeypatch.context() as patch:
        patch.setattr(model.decoder_es, 'positions', torch.nn.Parameter(model.decoder_en.positions.detach()))
        with pytest.raises(ValueError, match='Aliased'):
            scoring.score('main', model, None, {}, groups)
    with monkeypatch.context() as patch:
        patch.setitem(model.encoder_en.tokenizer.ids, 'e1', 0)
        with pytest.raises(ValueError, match='tokenizer'):
            scoring.score('main', model, None, {}, groups)
    with monkeypatch.context() as patch:
        patch.setattr(model.decoder_en, 'MAX_OUTPUT', 9)
        with pytest.raises(ValueError, match='ceiling'):
            scoring.score('main', model, None, {}, groups)
    with torch.no_grad():
        prefix.core.initial.add_(1)
    with pytest.raises(ValueError, match='prefix'):
        scoring.score('replacement', *fixture)


def test_actual_route_not_just_manifest(fixture, monkeypatch):
    model, prefix, parts, groups = fixture
    roots = model, prefix, *parts.values()
    before = _state(*roots)
    with monkeypatch.context() as patch:
        patch.setattr(parts['decoder', 'en'], 'decode', model.decoder_en.decode)
        with pytest.raises(ValueError, match='active modules'):
            scoring.score('replacement', *fixture)
    assert _state(*roots) == before
    with monkeypatch.context() as patch:
        decode = model.decoder_es.decode
        patch.setattr(model.decoder_es, 'decode', lambda answer: decode(answer.to('cpu')))
        with pytest.raises(ValueError, match='active modules'):
            scoring.score('main', model, None, {}, groups)
    assert _state(*roots) == before
    source = e14_swap._source

    def wrong(model, parts, name, batch):
        return source(model, parts, 'incumbent-es', batch)

    monkeypatch.setattr(e14_swap, '_source', wrong)
    with pytest.raises(ValueError, match='active modules'):
        scoring.score('main', model, None, {}, groups)
    assert _state(*roots) == before


def test_incomplete_batch_and_nonfinite_weights(fixture, monkeypatch):
    model, _, _, groups = fixture
    decode = model.decoder_en.decode

    def truncate(answer):
        rows = decode(answer)
        return rows if len(rows) == 16 else rows[:-1]

    monkeypatch.setattr(model.decoder_en, 'decode', truncate)
    with pytest.raises(ValueError, match='Incomplete route batch'):
        scoring.score('main', model, None, {}, groups)
    with torch.no_grad():
        model.encoder_es.positions[0, 0] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        scoring.score('main', model, None, {}, groups)


def test_exception_rollback_and_partner_drift(fixture, monkeypatch):
    model, prefix, parts, groups = fixture
    roots = model, prefix, *parts.values()
    before = _state(*roots)

    def fail(*args):
        raise ArithmeticError('synthetic failure')

    monkeypatch.setattr(parts['encoder', 'en'], 'forward', fail)
    with pytest.raises(ArithmeticError):
        scoring.score('replacement', *fixture)
    assert _state(*roots) == before

    def mutate(*args):
        next(model.decoder_en.parameters()).add_(1)
        fail()

    monkeypatch.setattr(parts['encoder', 'en'], 'forward', mutate)
    with pytest.raises(RuntimeError, match='changed a partner'):
        scoring.score('replacement', *fixture)
    assert _state(*roots) == before
