import random

import pytest
import torch
from torch.nn import functional as F

from scripts import run_d13 as run, role_core, role_data
from trashpanda.cognition import tasks
from trashpanda.cognition.config import Config, Wire
from trashpanda.cognition.training import System, weight_hash


@pytest.fixture
def model():
    vocab = {k: list(run.corpus.tokenizer(k).words) for k in ('en','es')}
    return role_core.configure(System(Config(wire=Wire(input_slots=32, memory_slots=32)), vocab), 'separate').eval().requires_grad_(False)


def test_replay(model, tmp_path):
    initial = run.frozen(model)
    run.pilot(model, tmp_path/'pilot', False)
    assert initial == run.frozen(model)


def test_banked_objective(model, monkeypatch):
    rng = random.Random(401)
    batch = [role_data.sample(rng, g, False)[0] for g in role_data.GROUPS[:4]]
    part, opt = run.make(model, 'encoder_es', 401)
    inputs = model.anchor.inputs
    seen = []

    def spy(fields):
        assert not torch.is_grad_enabled()
        assert torch.equal(fields, run.pad_fields([tasks.structured_rows(t, 32) for t in batch], 32))
        seen.append(inputs(fields))
        return seen[-1]

    monkeypatch.setattr(model.anchor, 'inputs', spy)
    loss = run.objective(model, part, 'es', batch)
    target, = seen
    for valid, n in zip(target.valid, (2,6,6,3)):
        assert valid.nonzero().flatten().tolist() == [i+b for b in (0,16) for i in range(n)]
    slots, logits = part(part.tokenizer.batch([tasks.render(t, 'es', 0) for t in batch]))
    expected = torch.stack([(x[v]-y[v]).square().mean() for x,y,v in
                            zip(slots.values, target.values, target.valid)]).mean()
    torch.testing.assert_close(loss, expected + F.binary_cross_entropy_with_logits(logits, target.valid.float()))
    assert not target.values.requires_grad
    loss.backward()
    assert all(p.grad is not None for p in part.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_decoder_boundary(model, tmp_path):
    key = 'decoder_en'
    part, opt = run.make(model, key, 1)
    batch = run.gold(model, part, 'en')
    assert not batch[0].values.requires_grad and batch[1].size(0) == 16
    run.update(model, part, opt, 'en', batch)
    path = tmp_path/'decoder.pt'
    torch.save(run.snapshot(part, opt, 1, 1, []), path)
    saved = torch.load(path, weights_only=True)
    with pytest.raises(ValueError):
        run.reload_fit(model, key, saved, 2, 1)
    restored, opt2 = run.reload_fit(model, key, saved, 1, 1)
    for module, optimizer in [(part, opt), (restored, opt2)]:
        run.update(model, module, optimizer, 'en', batch)
    assert weight_hash(part) == weight_hash(restored)


def test_terminal_fixture(model, tmp_path, monkeypatch):
    """Exercise the worker, receipt and reference stop with a tiny synthetic fixture."""
    rng = random.Random(203)
    groups = {g: [role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(8)]
              for g in role_data.GROUPS[:4]}
    splits = dict(validation=groups, test=groups, en=groups, es=groups)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run.parent, 'SEEDS', [13100])
    monkeypatch.setattr(run.parent, 'vocabulary', lambda: {})
    monkeypatch.setattr(run, 'restore', lambda *args: model)
    monkeypatch.setattr(run.corpus, 'generate', lambda: splits)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'T4-fixture')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda i: type('Fixture', (), {'total_memory': 0}))
    monkeypatch.setattr('sys.argv', ['fixture', '--parent', '.', '--output', 'out', '--deadline', '100',
                                    '--seconds', '120', '--revision', 'fixture'])
    inputs = tmp_path/'docs/experiments/d13-inputs.json'
    inputs.parent.mkdir(parents=True)
    run.write_json(inputs, dict(initial={'13100': run.frozen(model)}))
    monkeypatch.setattr(run, 'BUDGET', dict.fromkeys(run.PARTS, 2))
    monkeypatch.setattr(run, 'INTERVAL', 2)
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        run.main()
    finally:
        torch.use_deterministic_algorithms(deterministic)
    result = tmp_path/'out/result'
    assert run.json.loads((result/'complete.json').read_bytes())['status'] == 'weak reference'
    assert (result/'after.json').read_bytes() == (tmp_path/'out/scoring/seals.json').read_bytes()
