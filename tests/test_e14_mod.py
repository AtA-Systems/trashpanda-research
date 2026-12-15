"""CPU-only synthetic gradient and routing checks for 14A."""
import random

import pytest
import torch

from scripts import e14_mod as mod, role_data
from trashpanda.cognition import tasks
from trashpanda.cognition.training import weight_hash


@pytest.fixture
def batch():
    rng = random.Random(71)
    return [t for group in role_data.GROUPS[:4] for _ in range(2)
            for t in role_data.sample(rng, group, False)]


def count(module):
    return sum(p.numel() for p in module.parameters())


def active(module):
    return any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())


def test_inventory_and_initial_pairing():
    prefix, s, j, j0 = [mod.build(a, 73, 'cpu') for a in ('prefix', 'S', 'J', 'J0')]
    assert len({weight_hash(m.core) for m in (prefix, s, j, j0)}) == 1
    assert weight_hash(prefix.anchor) == weight_hash(j.anchor)
    assert weight_hash(s) == weight_hash(j)
    assert count(prefix.reference) == 1_143_852
    assert sum(p.numel() for p in prefix.parameters() if p.requires_grad) == 2_907_730
    assert count(s.core) == 1_703_426
    assert count(s) - count(s.anchor) == 6_337_142
    assert count(s.core) + count(s.encoder_en) + count(s.decoder_es) == 4_020_284
    assert count(j0) == 6_336_628 and not hasattr(j0, 'anchor')
    for name, p in j0.named_parameters():
        assert 'validity_head' not in name
        assert torch.equal(p, j.get_parameter(name))


def test_prefix_unshifted_once(batch, monkeypatch):
    model = mod.build('prefix', 73, 'cpu')
    calls = []
    original = mod.role_core.layout

    def layout(fields, arm):
        banked = original(fields, arm)
        calls.append(banked)
        return banked

    monkeypatch.setattr(mod.role_core, 'layout', layout)
    mod.loss(model, 'prefix', batch, 'es', 'es').backward()
    fields, = calls
    assert fields[:, [5, 21], 0].ne(0).any(0).all()
    assert not fields[:, [6, 22]].any()
    assert not fields[:, :16, 4:].any() and not fields[:, 16:, 1:4].any()
    for part in (model.core, model.core_heads, model.reference, model.anchor.input_projection,
                 model.anchor.answer_projection, model.anchor.answer_head, model.core.read_head):
        assert active(part)
    assert not active(model.anchor.field_head)


@pytest.mark.parametrize('arm', ['S', 'J', 'J0'])
@pytest.mark.parametrize('src,dst', [('en', 'es'), ('es', 'en'), ('en', 'en'), ('es', 'es')])
def test_routing(arm, src, dst, batch, monkeypatch):
    model = mod.build(arm, 73, 'cpu')
    enc = model.get_submodule('encoder_' + src)
    dec = model.get_submodule('decoder_' + dst)
    shapes, passes, masks = [], [], []
    enc.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
    dec.register_forward_pre_hook(lambda _, args: passes.append(args[0].values.requires_grad))
    run = mod._run

    def capture(m, slots):
        masks.append(slots.valid)
        return run(m, slots)

    monkeypatch.setattr(mod, '_run', capture)
    if arm == 'J0':
        monkeypatch.setattr(tasks, 'structured_rows', lambda *_: pytest.fail('structured leak'))
    else:
        with torch.no_grad():
            enc.validity_head.bias.fill_(-100)  # force argmax fallback, not gold
    value = mod.loss(model, arm, batch, src, dst)
    assert value.ndim == 0 and torch.isfinite(value)
    value.backward()
    assert shapes == [(16, 32)]
    assert passes == {'S': [False], 'J': [False, True], 'J0': [True]}[arm]
    if arm == 'S':
        assert not masks and not any(p.requires_grad for p in model.core.parameters())
    else:
        mask, = masks
        assert (mask.sum(1) == (32 if arm == 'J0' else 1)).all()
    assert active(enc.embedding) and active(dec.output)
    assert active(model.core.input_adapter) == (arm != 'S')
    assert active(enc.validity_head) == (arm != 'J0')
    for name, part in model.named_children():
        if part not in (enc, dec, model.core):
            assert all(p.grad is None for p in part.parameters()), name


def test_joint_ce_reaches_encoder_not_validity(batch):
    s, j = [mod.build(a, 74, 'cpu') for a in ('S', 'J')]
    for m in (s, j):
        mod.loss(m, m.arm, batch, 'en', 'es').backward()
    assert torch.equal(s.encoder_en.validity_head.weight.grad, j.encoder_en.validity_head.weight.grad)
    assert not torch.equal(s.encoder_en.adapter.weight.grad, j.encoder_en.adapter.weight.grad)
    assert not torch.equal(s.decoder_es.output.weight.grad, j.decoder_es.output.weight.grad)


def test_reject_bad_inputs(batch):
    with pytest.raises(ValueError):
        mod.build('M', 73, 'cpu')
    m = mod.build('J0', 73, 'cpu')
    long = role_data.sample(random.Random(1), 'long_early', False)
    for arm, rows, src in [('J', batch, 'en'), ('J0', batch[:-1], 'en'),
                           ('J0', batch, 'xx'), ('J0', long * 8, 'en')]:
        with pytest.raises(ValueError):
            mod.loss(m, arm, rows, src, 'es')
