"""CPU only, synthetic quartets and random miniature language modules."""
from copy import deepcopy
import random
from types import SimpleNamespace

import pytest
import torch

from scripts import e14g_audit as audit, role_core, role_data
from trashpanda.cognition.language import TextEncoder


@pytest.fixture
def case(monkeypatch):
    rng = random.Random(710)
    validation = {g: [role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(128)]
                  for g in audit.d.design.TASKS}
    cfg = SimpleNamespace(wire=SimpleNamespace(width=8, input_slots=32), heads=2, ffn_width=16)
    parent = torch.nn.Module()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(800)
        parent.anchor = role_core.BankedAnchor(cfg, 'separate')
        parent.encoder_es = TextEncoder(cfg, audit.d13_data.tokenizer('es'))
    parent.eval().requires_grad_(False)
    source, component = deepcopy(parent.encoder_es), deepcopy(parent.encoder_es)
    component.queries[17].add_(1)

    def decode(model, slots):
        assert model is parent and len(slots.values) == 32
        assert not slots.values[~slots.valid].any()
        return {dst: [(audit.d13_data.answer('e0', dst), False)]*32 for dst in ('en', 'es')}

    monkeypatch.setattr(audit.surgery, '_decode', decode)
    return parent, source, component, 'es', 17, dict(validation=validation)


def test_post_seal(case):
    parent, source, component, lang, _, pools = case
    result = audit.evaluate(*case, True)
    assert result['isolated'] is True
    assert result['S'] == audit.e14e_sweep.local(component, parent.anchor, dict(language=lang), pools)
    for k, m in [('parent', parent), ('source', source), ('component', component), ('anchor', parent.anchor)]:
        assert result[k+'_sha'] == audit.weight_hash(m)
    for group, worlds in pools['validation'].items():
        rows = [x for w in worlds[32:] for x in w[:2]]
        loss, mse, valid, logits = audit.e14e_sweep.forward(component, parent.anchor, dict(language=lang), rows)
        counts = valid.sum(0)
        assert counts.max() == 192
        assert result['V']['groups'][group] == dict(loss=loss.item(), valid=counts.tolist(),
            mse=(mse.sum(0)/counts.clamp_min(1)).tolist(), wrong_validity=int(((logits >= 0) != valid).sum()))
        arity = 2 if group == 'one' else 4
        gold = [audit.tasks.execute(x)[0] for w in worlds[32:] for x in w[:arity]]
        for dst in ('en', 'es'):
            outputs = [(audit.d13_data.answer('e0', dst), False)]*len(gold)
            expected = audit.d.cell(outputs, gold, dst, arity)
            expected.update(form_bits=['f'*24]*2, exhausted_bits=['0'*24]*2)
            assert result['cells'][group][dst] == dict(incumbent=expected, refit=expected)


@pytest.mark.parametrize('call,logit', [(1, False), (2, True), (5, False), (11, True)])
def test_non_target_drift_including_edits(case, call, logit):
    lengths = []

    def drift(module, args, output):
        lengths.append(len(args[0]))
        if len(lengths) == call:
            tensor = output[1] if logit else output[0].values
            tensor[0, 31] += .00001

    case[1].register_forward_hook(drift)
    assert audit.evaluate(*case, True)['isolated'] is False
    assert lengths == [64, 192] + [64, 192, 192]*3


def test_weights_and_partition(case):
    case[2].queries[0].add_(.1)
    assert audit.evaluate(*case, True)['isolated'] is False
    assert audit.evaluate(*case, False)['isolated'] is None
    case[-1]['validation']['one'].pop()
    with pytest.raises(ValueError, match='quartets'):
        audit.evaluate(*case, False)


def test_form_exhaustion_are_ab_only():
    outputs = [(audit.d13_data.answer('e0', 'en'), False)]*384
    outputs[0] = ('e0', False)
    outputs[2] = outputs[-3] = ('e0', True)
    cell = audit._cell(outputs, ['e0']*384, 'en', 4)
    assert cell['exhausted_bits'] == ['0'*24, '8'+'0'*23]
    assert cell['form_bits'] == ['f'*23+'e', '7'+'f'*23]
    assert (cell['form'], cell['exhausted']) == (190, 1)
    assert int(cell['all_four'], 16) == 2**95-2
