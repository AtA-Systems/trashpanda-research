"""CPU checks for synthetic validation without training-time supervision."""
import random
from types import SimpleNamespace

import pytest
import torch

from scripts import d13_data, e14_lm, e14_mod, role_data
from scripts.e14_decode import decode
from trashpanda.cognition import tasks


@pytest.fixture
def batch():
    rng = random.Random(71)
    return [t for group in role_data.GROUPS[:4] for _ in range(3)
            for t in role_data.sample(rng, group, False)][:17]


def forbidden(*args, **kwargs):
    pytest.fail('Training-only path reached during validation')


@pytest.mark.parametrize('arm', ['S', 'J', 'J0', 'M', 'M+'])
def test_isolated_predictions_without_supervision(arm, batch, monkeypatch):
    module = e14_lm if arm.startswith('M') else e14_mod
    model = module.build(arm, 73, 'cpu').eval()
    monkeypatch.setattr(tasks, 'execute', forbidden)
    monkeypatch.setattr(tasks, 'structured_rows', forbidden)
    monkeypatch.setattr(d13_data, 'answer', forbidden)
    if module is e14_lm:
        monkeypatch.setattr(model, 'forward', forbidden)
        if arm == 'M+':
            for head in model.heads.values():
                monkeypatch.setattr(head, 'forward', forbidden)
    else:
        monkeypatch.setattr(model.encoder_es, 'forward', forbidden)
        monkeypatch.setattr(model.decoder_en, 'decode', forbidden)
        if arm != 'J0':
            monkeypatch.setattr(model.anchor, 'inputs', forbidden)
            monkeypatch.setattr(model.anchor, 'answers', forbidden)
            with torch.no_grad():
                model.encoder_en.validity_head.bias.fill_(-100)
        run = e14_mod._run

        def check_mask(m, slots):
            assert (slots.valid.sum(1) == (32 if arm == 'J0' else 1)).all()
            return run(m, slots)

        monkeypatch.setattr(e14_mod, '_run', check_mask)

    outputs = decode(model, batch, 'en', 'es')
    assert len(outputs) == len(batch)
    assert all(isinstance(s, str) and isinstance(done, bool) and len(s.split()) <= 8
               for s, done in outputs)
    # Change neighbours, row positions and batch size without changing these inputs.
    indices = [16, 0, 7, 13] * 4
    assert decode(model, [batch[i] for i in indices], 'en', 'es') == [outputs[i] for i in indices]


def test_lm_per_row_frontier_and_eos(batch, monkeypatch):
    model = e14_lm.build('M+', 73, 'cpu').eval()
    prefixes = [e14_lm.prompt(t, 'es', 'en') for t in batch]
    assert len(set(map(len, prefixes))) > 1
    ids = e14_lm.IDS
    word, eos = ids['e0'], ids['<eos>']
    lengths = [i % 9 for i in range(len(batch))]
    calls = 0

    def forward(*, input_ids, use_cache):
        nonlocal calls
        assert not use_cache and not torch.is_grad_enabled()
        logits = torch.zeros(*input_ids.shape, len(ids))
        logits[:, :, [ids['<pad>'], ids['<bos>']]] = 10
        for i, (prefix, length) in enumerate(zip(prefixes, lengths)):
            expected = prefix + [word] * min(calls, length) + [eos] * (calls > length)
            assert input_ids[i].tolist() == expected + [ids['<pad>']] * (input_ids.size(1) - len(expected))
            logits[i, len(expected) - 1, eos if calls == length else word] = 5
        calls += 1
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model.lm, 'forward', forward)
    assert decode(model, batch, 'es', 'en') == [(' '.join(['e0'] * n), n == 8) for n in lengths]
    assert calls == 8
