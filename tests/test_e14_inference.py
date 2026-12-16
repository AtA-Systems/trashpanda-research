"""Synthetic CPU checks only; no manifests or evaluation pools."""
import json

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts import e14_decode, e14_inference as inference, e14_lm, e14_mod, e14_profile
from trashpanda.cognition import tasks
from trashpanda.cognition.costs import frozen_parameters


def validation():
    fixtures = [e14_profile.fixture(i) for i in range(4)]
    return {group: [batch[i:i + 4] for batch in fixtures]
            for group, i in [('one', 0), ('early', 4), ('late', 8), ('variables', 12)]}


@pytest.mark.parametrize('arm,api,path', [('J', e14_mod, 'decode'), ('M+', e14_lm, 'decode_cached')])
def test_profile(arm, api, path, monkeypatch):
    panel = validation()
    model = api.build(arm, 11, 'cpu')
    decode = getattr(e14_decode, path)
    calls = []

    def record(model, rows, src, dst):
        key = (src, dst, len(rows))
        calls.append(key)
        if len(rows) == 1 and calls.count(key) == 1:
            return decode(model, rows, src, dst)  # real full-length trace
        # Exercise every timed call without benchmarking the CPU in CI.
        return [('', False)] * (len(rows) - 1) + [('word', False)]

    monkeypatch.setattr(e14_decode, path, record)
    monkeypatch.setattr(tasks, 'execute', lambda *_: pytest.fail('solver'))
    fast = torch.backends.mha.get_fastpath_enabled()
    flags = [p.requires_grad for p in model.parameters()]
    report = inference.profile(model, panel)
    json.dumps(report, allow_nan=False)
    assert model.training and flags == [p.requires_grad for p in model.parameters()]
    assert torch.backends.mha.get_fastpath_enabled() == fast
    assert (report['warmups'], report['measured']) == (3, 12)
    assert set(report['routes']) == {'en-en', 'en-es', 'es-en', 'es-es'}
    for key, route in report['routes'].items():
        assert sum(route['fixed_ops_per_answer'].values()) == route['cumulative_flops_per_answer'][-1]
        for size in (1, 32):
            row = route[str(size)]
            assert calls.count((*key.split('-'), size)) == 15 + int(size == 1)
            assert len(row['samples_ms']) == 12
            assert row['latency_ms']['p95'] == max(row['samples_ms'])
            assert row['answers_per_second'] == pytest.approx(12000 * size / sum(row['samples_ms']))
            actual, fixed = (row['flops_per_answer'][name] for name in ('actual', 'fixed'))
            assert actual['steps'] == max(row['generated_lengths']) <= fixed['steps'] == 8
            assert actual['total'] == actual['prefill'] + actual['generation'] <= fixed['total']

    # Independent full-batch trace checks linear scaling and two-step cost.
    decoder = model.lm if arm == 'M+' else model.decoder_en
    eos = e14_lm.IDS['<eos>'] if arm == 'M+' else decoder.tokenizer.EOS
    steps = []

    def force_two(module, args, output):
        logits = output.logits if arm == 'M+' else output
        logits[:, -1, eos] = 10000 if steps else -10000
        steps.append(1)

    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with frozen_parameters(model.eval()), sdpa_kernel(SDPBackend.MATH), decoder.register_forward_hook(force_two):
            total, _ = e14_profile.trace(lambda: decode(model, inference._panel(panel), 'es', 'en'))
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    assert total == 32 * report['routes']['es-en']['32']['flops_per_answer']['actual']['total']


def test_reject_other_splits_and_training_pairs():
    panel = validation()
    with pytest.raises(ValueError):
        inference._panel({'validation': panel, 'test': None})
    panel['early'][0] = panel['early'][0][:2]
    with pytest.raises(ValueError):
        inference._panel(panel)
