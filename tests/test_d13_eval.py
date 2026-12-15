import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import d13_eval, role_core, role_data
from trashpanda.cognition import tasks
from trashpanda.cognition.config import Config
from trashpanda.cognition.interfaces import Decoded, Wire
from trashpanda.cognition.language import TextDecoder, TextEncoder, Tokenizer
from trashpanda.cognition.training import System, weight_hash


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    rng = random.Random(17)
    test = {g: [role_data.intervene(rng, role_data.sample(rng, g, True))]
            for g in ('one', 'early', 'late', 'variables')}
    languages = ('en', 'es')
    vocab = {}
    for lang in languages:
        words = {w for worlds in test.values() for t in worlds[0] for variant in (0, 1)
                 for w in tasks.render(t, lang, variant).split()}
        vocab[lang] = ['<pad>', '<bos>', '<eos>', '<unk>', *sorted(words)]
    config = Config(wire=Wire(input_slots=32, memory_slots=32))
    model = role_core.configure(System(config, vocab), 'separate').eval().requires_grad_(False)
    parts = {f'{name}_{lang}': cls(model.config, Tokenizer(vocab[lang])).eval().requires_grad_(False)
             for lang in languages for name, cls in [('encoder', TextEncoder), ('decoder', TextDecoder)]}
    return model, parts, test


def test_reference_matches_archived_inference(setup):
    model, _, test = setup
    test = {'one': test['one'] * 9}
    rows, diagnostics = d13_eval.evaluate(13100, model, {}, test, reference=True)
    assert diagnostics == [] and len(rows) == 9
    expected = role_core.predict(model, test['one'])
    for i, row in enumerate(rows):
        assert (row['world'], row['template'], row['source'], row['target']) == (i, 0, 'structured', 'original')
        assert row['fidelity'] is None
        assert [None if end else text for text, end in zip(row['texts'], row['exhausted'])] == [
            p['answer'] for p in expected[i]]
        assert row['correct'] == [p['answer'] == tasks.execute(t)[0]
                                  for p, t in zip(expected[i], test['one'][i])]


def test_matched_paths_and_predicted_masks(setup, monkeypatch):
    model, parts, test = setup
    monkeypatch.setitem(sys.modules, 'scripts.d13_data', SimpleNamespace(parse=lambda text, lang: (None, False)))
    before = weight_hash(model)
    for lang, bias in [('en', -1.), ('es', 1.)]:
        head = parts[f'encoder_{lang}'].validity_head
        head.weight.zero_()
        head.bias.fill_(bias)
    seen = []
    unroll = d13_eval.unroll

    def capture(core, config, inputs, contexts, *, fixed_depth):
        assert fixed_depth == 8 and not torch.is_grad_enabled()
        seen.append(inputs)
        return unroll(core, config, inputs, contexts, fixed_depth=fixed_depth)

    monkeypatch.setattr(d13_eval, 'unroll', capture)
    rows, diagnostics = d13_eval.evaluate(13101, model, parts, test, reference=False)
    json.dumps([rows, diagnostics], allow_nan=False)
    assert weight_hash(model) == before
    assert len(seen) == 5 * len(test)
    assert len(rows) == 14 * len(test)
    assert len(diagnostics) == 16 * len(test)
    for index, (group, worlds) in enumerate(test.items()):
        paths = {(r['source'], r['template'], r['target']) for r in rows if r['group'] == group}
        assert paths == {('structured', 0, 'en'), ('structured', 0, 'es')} | {
            (s, v, t) for s in ('en', 'es') for v in (0, 1) for t in ('original', 'en', 'es')}
        structured = seen[index * 5]
        for k, (variant, lang) in enumerate([(0, 'en'), (0, 'es'), (1, 'en'), (1, 'es')]):
            texts = [tasks.render(t, lang, variant) for t in worlds[0]]
            encoder = parts[f'encoder_{lang}']
            expected = encoder.encode(texts)
            actual = seen[index * 5 + k + 1]
            assert torch.equal(actual.valid, expected.valid)
            torch.testing.assert_close(actual.values, expected.values)
            full, _ = encoder(encoder.tokenizer.batch(texts))
            records = [d for d in diagnostics if (d['group'], d['template'], d['lang']) == (group, variant, lang)]
            assert [d['member'] for d in records] == list(range(4))
            for i, d in enumerate(records):
                assert d['world'] == 0 and d['seed'] == 13101
                assert d['forced_valid'] == (lang == 'en')
                assert d['raw_valid'] == [lang == 'es'] * 32
                assert d['valid'] == actual.valid[i].tolist()
                assert d['target_valid'] == structured.valid[i].tolist()
                assert not d['exact_mask']
                assert d['missing'] == (structured.valid[i] & ~actual.valid[i]).nonzero().flatten().tolist()
                assert d['spurious'] == (actual.valid[i] & ~structured.valid[i]).nonzero().flatten().tolist()
                for bank, start in [('fact', 0), ('query', 16)]:
                    mask = structured.valid[i, start:start+16]
                    diff = (full.values[i] - structured.values[i])[start:start+16][mask]
                    assert d['alignment'][bank] == pytest.approx(diff.square().mean().item())


def test_form_semantics_and_exhaustion_are_separate(setup, monkeypatch):
    model, parts, test = setup
    gold = [tasks.execute(t)[0] for t in test['one'][0]]
    outputs = [Decoded(gold[0]), Decoded('en ' + gold[0]), Decoded('en ' + gold[2], True), Decoded('??')]

    def parse(text, lang):
        return (None if text == '??' else text.split()[-1], text.startswith(lang + ' '))

    monkeypatch.setitem(sys.modules, 'scripts.d13_data', SimpleNamespace(parse=parse))
    for decoder in (model.decoder_en, parts['decoder_en'], parts['decoder_es']):
        monkeypatch.setattr(decoder, 'decode', lambda answer: outputs)
    rows, _ = d13_eval.evaluate(13102, model, parts, {'one': test['one']}, reference=False)
    for row in rows:
        assert row['texts'] == [o.text for o in outputs]
        assert row['correct'] == [True, False, False, False]
        assert row['exhausted'] == [False, False, True, False]
        assert row['fidelity'] == {'original': None, 'en': [False, True, False, False],
                                   'es': [False] * 4}[row['target']]


def test_fail_closed(setup):
    model, parts, test = setup
    parts['encoder_en'].train()
    with pytest.raises(ValueError, match='Unsealed'):
        d13_eval.evaluate(1, model, parts, test, reference=False)
    encoder = parts['encoder_en'].eval()
    with pytest.raises(ValueError, match='Unknown'):
        d13_eval._encode(encoder, ['not-in-vocabulary'])
    encoder.validity_head.bias.fill_(float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        d13_eval._encode(encoder, [tasks.render(test['one'][0][0], 'en', 0)])
