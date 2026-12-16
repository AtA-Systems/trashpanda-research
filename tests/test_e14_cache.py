"""CPU parity and forward-contract checks for cached 14A validation."""
import random
from types import SimpleNamespace

import pytest
import torch

from scripts import e14_lm, role_data
from scripts.e14_decode import decode, decode_cached
from trashpanda.cognition import tasks


@pytest.mark.parametrize('arm,src,dst', [('M', 'en', 'es'), ('M+', 'es', 'en')])
def test_native_parity(arm, src, dst, monkeypatch):
    rng = random.Random(71)
    batch = [t for group in role_data.GROUPS[:4] for t in role_data.sample(rng, group, False)]
    rng.shuffle(batch)
    assert len({len(e14_lm.prompt(t, src, dst)) for t in batch}) > 1
    model = e14_lm.build(arm, 73, 'cpu').eval()

    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected supervision or auxiliary path')

    monkeypatch.setattr(tasks, 'execute', forbidden)
    monkeypatch.setattr(model, 'forward', forbidden)
    expected = decode(model, batch, src, dst)
    assert decode_cached(model, batch, src, dst) == expected
    assert decode_cached(model, batch[::-1], src, dst, max_batch=1) == expected[::-1]


def test_group_frontiers_and_budget(monkeypatch):
    model = e14_lm.build('M', 73, 'cpu').eval()
    limit = e14_lm.CONTEXT - e14_lm.GENERATION - 4
    monkeypatch.setattr(tasks, 'render', lambda n, *_: ' '.join(['e0'] * n))
    batch = [limit, 1, limit, 2, limit]
    lengths = [0, 2, 7, 0, 8]
    ids = e14_lm.IDS
    pad, bos, eos, word = (ids[w] for w in ('<pad>', '<bos>', '<eos>', 'e0'))
    calls = {}

    def forward(*, input_ids, past_key_values, use_cache, logits_to_keep):
        assert use_cache and logits_to_keep == 1 and not torch.is_grad_enabled()
        if past_key_values is None:
            n = input_ids.size(1) - 4
            assert n not in calls
            calls[n] = 0
            assert input_ids.tolist() == [e14_lm.prompt(n, 'en', 'es')] * batch.count(n)
        else:
            n, previous = past_key_values
            assert input_ids.tolist() == [[t] for t in previous]
        step = calls[n]
        calls[n] += 1
        targets = [length for size, length in zip(batch, lengths) if size == n]
        logits = torch.zeros(len(targets), 1, len(ids))
        logits[:, :, [pad, bos]] = 10
        previous = []
        for i, length in enumerate(targets):
            token = eos if step == length else word
            logits[i, 0, token] = 5
            previous.append(pad if step > length else token)
        return SimpleNamespace(logits=logits, past_key_values=(n, previous))

    monkeypatch.setattr(model.lm, 'forward', forward)
    assert decode_cached(model, batch, 'en', 'es') == [
        (' '.join(['e0'] * n), n == 8) for n in lengths]
    assert calls == {limit: 8, 1: 3, 2: 1}
    with pytest.raises(ValueError, match='context'):
        decode_cached(model, [limit + 1], 'en', 'es')


def test_cached_rejects_invalid_inputs_and_outputs(monkeypatch):
    model = e14_lm.build('M', 73, 'cpu')
    with pytest.raises(ValueError):
        decode_cached(model, [], 'en', 'es')
    model.eval()
    with pytest.raises(ValueError, match='max_batch'):
        decode_cached(model, [], 'en', 'es', max_batch=0)
    with pytest.raises(ValueError):
        decode_cached(model, [], 'en', 'xx')
    with pytest.raises(ValueError):
        decode_cached(SimpleNamespace(training=False, arm='J'), [], 'en', 'es')
    monkeypatch.setattr(tasks, 'render', lambda *_: 'e0')
    out = SimpleNamespace(logits=torch.zeros(1, 1, len(e14_lm.VOCAB)))
    monkeypatch.setattr(model.lm, 'forward', lambda **kwargs: out)
    with pytest.raises(ValueError, match='cache'):
        decode_cached(model, [1], 'en', 'es')
    out.past_key_values = object()
    out.logits[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        decode_cached(model, [1], 'en', 'es')
