"""Synthetic unit fixtures only; do not open pools or trained checkpoints."""
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import e14e_diagnostic as diag
from trashpanda.cognition.interfaces import Slots


def graph(labels):
    return dict(family='graph', start='e0', labels=labels,
                edges=[['e1', 'l1', 'e3'], ['e0', 'l0', 'e1'], ['e0', 'l2', 'e2'],
                       ['e2', 'l1', 'e4'], ['e1', 'l3', 'e5'], ['e2', 'l3', 'e6']])


def test_slot_use_traces_actual_path_not_label_or_edge_order():
    a, b = graph(['l0', 'l1']), graph(['l2', 'l1'])
    assert diag._uses(a) and not diag._uses(b)
    assert diag._uses(a, 0) and not diag._uses(b, 0)
    assert diag._uses(b, 3) and not diag._uses(a, 3)
    instructions = [['set', 'e0', 'v0'], ['set', 'e1', 'v1']]
    assert diag._uses(dict(family='variables', target='e1', instructions=instructions))


def test_surgery_keeps_unmasked_payload_and_does_not_mutate():
    def slots(x, valid):
        return Slots(torch.tensor([[[x], [x+1], [x+2]]]), torch.tensor([[True, valid, True]]))
    fresh, old, gold = slots(1., False), slots(4., True), slots(7., True)
    cases = dict(diag._conditions(fresh, old, gold))
    assert cases['repair_values'].values.flatten().tolist() == [1, 8, 3]
    assert not cases['repair_values'].valid[0, 1]
    assert cases['repair_mask'].valid.all() and torch.equal(cases['repair_mask'].values, fresh.values)
    assert cases['repair_both'].valid.all() and cases['repair_both'].values[0, 1] == 8
    assert cases['transfer_both'].values[0, 1] == 5
    assert cases['reverse_both'].values.flatten().tolist() == [4, 2, 6]
    assert not cases['reverse_both'].valid[0, 1]
    assert cases['control_slot0'].values.flatten().tolist() == [7, 2, 3]
    assert old.valid.all() and not fresh.valid[0, 1] and fresh.values[0, 1] == 2


def test_paired_meaning_exhaustion_and_path_denominators():
    outputs = [('e0', False)] * 12
    outputs[5] = ('e0', True)
    outputs[8] = ('e0 e0', False)
    cell = diag._semantic(outputs, ['e0'] * 12, 'en', [(False, False), (True, False), (True, True)])
    assert cell['paired_accuracy'] == 1/3 and cell['form'] == 0
    assert cell['pair_slot1']['any'] == dict(worlds=2, paired=0, paired_accuracy=0)
    assert cell['pair_slot1']['neither']['paired'] == 1
    assert cell['uses_slot1'] == dict(n=3, correct=2, accuracy=2/3)
    assert cell['avoids_slot1']['correct'] == 2


@torch.inference_mode()
def test_synthetic_task_cpu_attention_and_routes():
    model = diag.mod.build('S', 17, 'cpu').eval().requires_grad_(False)
    a, b = graph(['l0', 'l1']), graph(['l2', 'l1'])
    report = diag._task(model, model.encoder_es, 'es', [[a, b, b, a]])
    assert report['fact_start'] == 8
    measured = report['diagnostics']['refit']
    assert measured == report['diagnostics']['incumbent']
    assert measured['mse'][1] >= 0 and measured['mse'][6] is None
    attention = torch.tensor(measured['attention'])
    assert attention.shape[0] == 3 and torch.allclose(attention.sum(-1), torch.ones_like(attention[..., 0]))
    assert torch.allclose(attention[..., 12:15].sum(-1), torch.tensor(measured['fact_mass']['1']))
    semantic = report['semantic']
    assert set(semantic['refit']) == {'en', 'es'}
    assert semantic['refit'] == semantic['incumbent']
    assert semantic['reverse_both']['en']['change'] == dict(baseline='incumbent', recovered=0, lost=0)
    assert semantic['repair_both']['es']['pair_slot1']['one']['worlds'] == 1
    json.dumps(report, allow_nan=False)


def test_plan_validation_only_parent_binding_and_resume(tmp_path, monkeypatch):
    parents = [t for t in diag.e14_lock.jobs() if t['endpoint'] == 'C' and t['arm'] == 'S']
    children = [t for t in diag.e14_lock.refits() if t['role'] == 'encoder']
    assert len(parents) == 5 and len(children) == 10
    manifest = {t['key']: dict(identity=dict(trial=t, step=t['end'], base={}), sha=t['key'])
                for t in parents + children}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(diag.e14_lock, 'check_base', lambda base: None)
    calls = []
    validation = {g: g for g in diag.d13_data.GROUPS}
    monkeypatch.setattr(diag.e14_worker, 'load', lambda path: {'validation': validation})
    monkeypatch.setattr(diag, '_parent', lambda inputs, parent, receipt: parent['key'])

    def component(path, identity, sha, device):
        assert device == 'cpu' and path == tmp_path / sha / 'state.pt'
        calls.append(sha)
        return SimpleNamespace(parent_sha=identity['trial']['parent_key'])

    monkeypatch.setattr(diag.e14_refit, 'load_component', component)
    monkeypatch.setattr(diag, '_task', lambda parent, encoder, lang, worlds: [parent, lang, worlds])
    out = tmp_path / 'out'
    diag.run(tmp_path, None, out)
    diag.run(tmp_path, None, out)
    assert len(calls) == 10 and len(list(out.iterdir())) == 5
    path = out / (parents[0]['key'] + '.json')
    assert json.loads(path.read_text())['languages']['en']['early'] == [parents[0]['key'], 'en', 'early']
    path.write_text('{')
    diag.run(tmp_path, None, out)
    assert len(calls) == 12
    manifest[children[0]['key']]['identity']['step'] -= 1
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='terminal identity'):
        diag.run(tmp_path, None, out)
