from copy import deepcopy
from types import SimpleNamespace
import time

import pytest
import torch

from scripts import interchangeable_bits as bits

pytestmark = pytest.mark.unit


def spec(role='encoder', basis='shared', seed=97, width=12):
    return dict(id='mechanics-' + role, role=role, seed=seed, width=width, basis=basis)


def config():
    return dict(lr=.003, batch=8, steps=dict(encoder=4, decoder=4), validate_every=2)


def test_dense_anchor_contract_and_private_basis():
    for basis in ('shared', 'private'):
        a = torch.tensor(bits.anchors(basis))
        assert a.shape == (8, 16)
        assert torch.equal(a @ a.T, torch.eye(8))
    assert bits.contract('shared') != bits.contract('private')
    bits.compatible(spec(), spec('decoder', width=25))
    with pytest.raises(ValueError, match='semantic interface'):
        bits.compatible(spec(), spec('decoder', 'private'))
    with pytest.raises(ValueError, match='roles'):
        bits.compatible(spec('decoder'), spec())


def test_data_reproducibility_balance_labels_and_separate_noise():
    a = bits.make_data('test', 97, 96)
    b = bits.make_data('test', 97, 96)
    assert bits.data_digest(a) == bits.data_digest(b)
    assert bits.data_digest(a) != bits.data_digest(bits.make_data('test', 98, 96))
    assert torch.bincount(a['y']).tolist() == [32, 32, 32]
    expected = torch.where(a['values'][:, 0] < a['values'][:, 1], 0,
                           torch.where(a['values'][:, 0] == a['values'][:, 1], 1, 2))
    assert torch.equal(a['y'], expected)
    assert torch.equal(a['z'], torch.tensor(bits.anchors('shared'))[a['values']])


def test_decoder_training_does_not_call_an_encoder(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('A learned training partner was used')
    monkeypatch.setattr(bits, 'model', forbidden)
    data = bits.make_data('decoder', 97, 64)
    anchors = torch.tensor(bits.anchors('shared'))[data['values']]
    assert torch.max(torch.abs(data['x'] - anchors)) <= 4 / 64


@pytest.mark.parametrize('role', ['encoder', 'decoder'])
def test_optimizer_boundary_resume_is_exact(role, tmp_path):
    torch.set_num_threads(1)
    s = spec(role)
    train = bits.make_data(role, 97, 32)
    val = bits.make_data(role, 98, 16)
    full = bits.train_part(s, train, val, config())
    half = bits.train_part(s, train, val, config(), until=2)
    path = tmp_path / 'boundary.pt'
    torch.save(half, path)
    saved = torch.load(path, weights_only=True)
    resumed = bits.train_part(s, train, val, config(), resume=saved)
    for key in ('current', 'best'):
        assert all(torch.equal(full[key][k], resumed[key][k]) for k in full[key])
    assert full['best_step'] == resumed['best_step']
    assert full['best_loss'] == resumed['best_loss']
    for key, state in full['optimizer']['state'].items():
        assert all(torch.equal(value, resumed['optimizer']['state'][key][name]) for name, value in state.items())
    bad = deepcopy(saved)
    bad['spec']['seed'] += 1
    with pytest.raises(ValueError, match='identity'):
        bits.train_part(s, train, val, config(), resume=bad)


def test_only_validation_can_select_and_encoder_ignores_task_labels():
    s = spec()
    data = bits.make_data('encoder', 97, 32)
    net = bits.model(s, 'cpu')
    a = bits.loss(net, data, 'encoder')
    changed = dict(data, y=2-data['y'])
    assert torch.equal(a, bits.loss(net, changed, 'encoder'))
    assert set(bits.specs()[0]) == {'id', 'role', 'width', 'seed', 'basis'}


def test_swap_evaluation_contracts_and_wire_size():
    torch.set_num_threads(1)
    plan = dict(components=bits.specs(), test_seed=97, test_examples=12)
    plan['data_hashes'] = {'test': bits.data_digest(bits.make_data('test', 97, 12))}
    states = {}
    for s in plan['components']:
        states[s['id']] = dict(best=bits.cpu_state(bits.model(s, 'cpu')), best_step=0, best_loss=1., elapsed=0.)
    report = bits.evaluate(plan, states, 'cpu')
    assert len(report['pairs']) == 30
    assert report['wire_bytes_per_example'] == 128
    assert report['sham_reload_exact']
    for i in range(5):
        for j in range(5):
            assert not report['pairs'][f'E{i}/D{j}']['rejected_by_contract']
    assert report['pairs']['Eprivate/D0']['rejected_by_contract']
    assert report['pairs']['E0/Dprivate']['forced_diagnostic']
    assert not report['pairs']['Eprivate/Dprivate']['rejected_by_contract']
    assert all(len(p['predictions']) == 12 for p in report['pairs'].values())
    from scripts.interchangeable_bits_summary import summarize
    summary = summarize(report)
    assert len(summary['primary_replacements']) == 8
    assert summary['pairs']['E0/D0']['accuracy_delta_pp'] == 0
    for row in summary['pairs'].values():
        assert abs(row['accuracy_delta_pp'] - 100 * (row['beneficial_cases']-row['harmful_cases'])/12) < 1e-12


def test_end_to_end_publication_and_completed_recovery_do_not_retrain(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    components = bits.specs()
    for i, component in enumerate(components):
        component.update(seed=9700+i, width=8)
    plan = dict(components=components, training=config(), train_examples=16, validation_examples=8,
                test_examples=12, test_seed=9799, source_files={}, gpu='test-fixture', torch='test-fixture',
                budget_seconds=14400, data_hashes={})
    for component in components:
        for split, offset, count in [('train', 10000, 16), ('validation', 20000, 8)]:
            plan['data_hashes'][component['id']+'/'+split] = bits.data_digest(bits.make_data(
                component['role'], component['seed']+offset, count, component['basis']))
    plan['data_hashes']['test'] = bits.data_digest(bits.make_data('test', 9799, 12))
    path = tmp_path/'plan.json'
    bits.write(path, plan)
    # A deliberately synthetic CPU fixture, never used as real CUDA evidence.
    pilot = dict(status='cuda_drive_resume_verified', plan=bits.identity(plan), research_result=False,
                 deterministic=True, warn_only=False, gpu='test-fixture', torch='test-fixture',
                 timing={role: {'elapsed': 1.} for role in ('encoder', 'decoder')})
    pilot_path = tmp_path/'pilot.json'
    bits.publish_json(tmp_path/'source-pilot.json', pilot_path, pilot)
    args = SimpleNamespace(plan=path, plan_sha256=bits.digest(path), pilot=pilot_path, device='cpu',
                           root=tmp_path/'local', drive=tmp_path/'durable', deadline=time.time()+8000)
    bits.run(args)
    result = bits.read(args.root/'results.json')
    assert bits.read(args.drive/'complete.json')['status'] == 'complete'
    bits.verify(args.drive/'results.json', bits.digest(args.root/'results.json'))
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed recovery attempted to train again')
    monkeypatch.setattr(bits, 'train_part', forbidden)
    bits.run(args)
    assert {k: v['predictions'] for k, v in result['pairs'].items()} == {
        k: v['predictions'] for k, v in bits.read(args.root/'results.json')['pairs'].items()}
