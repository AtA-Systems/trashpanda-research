"""Synthetic CPU update boundaries and modular forks."""
from hashlib import sha256
import random

import pytest
import torch

from scripts import e14_data, e14_mod, e14_state as state
from scripts.e14_profile import fingerprint
from scripts.e14_stream import Stream
from trashpanda.cognition.training import weight_hash


IDENTITY = dict(plan='test', job={'arm': 'prefix', 'seed': 19}, device='cpu', budget=10, step=1)
HISTORY = [{'step': 1, 'validation': [0.25, 0.5]}]


def sampler():
    pools = {lang: {g: [(i, -i) for i in range(10)] for g in e14_data.TRAIN}
             for lang in ('en', 'es')}
    return Stream(pools, 19, 16)


def fresh():
    model = torch.nn.Linear(3, 1)
    return dict(model=model, opt=torch.optim.AdamW(model.parameters(), foreach=False), stream=sampler())


def update(model, opt, stream):
    rows, src, dst = stream.next()
    x = torch.randn(3) + rows[0] + random.random()
    opt.zero_grad(set_to_none=True)
    model(x).square().backward()
    opt.step()
    return rows, src, dst, fingerprint(model, opt)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / 'step.pt'
    run = fresh()
    update(**run)
    run['opt'].param_groups[0]['lr'] = 0.02
    digest = state.save(path, **run, identity=IDENTITY, history=HISTORY)
    return path, digest, run


def test_exact_next_update(checkpoint):
    path, digest, run = checkpoint
    assert sha256(path.read_bytes()).hexdigest() == digest
    assert torch.load(path, weights_only=True)['identity'] == IDENTITY
    expected = update(**run)
    resumed = fresh()
    assert state.restore(path, **resumed, identity=IDENTITY, sha256=digest) == HISTORY
    assert update(**resumed) == expected


def test_immutable_and_verify_before_load(checkpoint, monkeypatch):
    path, digest, run = checkpoint
    with pytest.raises(FileExistsError):
        state.save(path, **run, identity=IDENTITY, history=[])
    assert sha256(path.read_bytes()).hexdigest() == digest
    path.write_bytes(path.read_bytes()[:-1])
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('Loaded corrupt file'))
    with pytest.raises(ValueError, match='SHA'):
        state.restore(path, **run, identity=IDENTITY, sha256=digest)


@pytest.mark.parametrize('change', [dict(plan='other'), dict(step=2), dict(device='cuda'),
                                    dict(job={'arm': 'prefix'}), dict(budget=10.0)])
def test_wrong_identity(checkpoint, change):
    path, digest, _ = checkpoint
    with pytest.raises(ValueError, match='identity'):
        state.restore(path, **fresh(), identity=IDENTITY | change, sha256=digest)


def test_boundary_and_nonfinite(tmp_path):
    path = tmp_path / 'bad.pt'
    run = fresh()
    with pytest.raises(ValueError, match='step'):
        state.save(path, **run, identity=IDENTITY, history=[])
    update(**run)
    with pytest.raises(ValueError, match='Nonfinite'):
        state.save(path, **run, identity=IDENTITY, history=[{'score': float('nan')}])
    next(iter(run['opt'].state.values()))['exp_avg'].fill_(float('inf'))
    with pytest.raises(ValueError, match='Nonfinite'):
        state.save(path, **run, identity=IDENTITY, history=[])
    assert not path.exists()


def test_restore_checks_state(checkpoint):
    path, digest, _ = checkpoint
    run = fresh()
    run['opt'].param_groups[0]['params'].reverse()
    with pytest.raises(ValueError, match='layout'):
        state.restore(path, **run, identity=IDENTITY, sha256=digest)
    payload = torch.load(path, weights_only=True)
    payload['weights']['weight'].add_(1)
    torch.save(payload, path)
    with pytest.raises(ValueError, match='fingerprint'):
        state.restore(path, **fresh(), identity=IDENTITY, sha256=sha256(path.read_bytes()).hexdigest())
    payload['weights']['weight'].fill_(float('nan'))
    torch.save(payload, path)
    with pytest.raises(ValueError, match='Nonfinite'):
        state.restore(path, **fresh(), identity=IDENTITY, sha256=sha256(path.read_bytes()).hexdigest())


def test_prefix_fork(tmp_path):
    path = tmp_path / 'prefix.pt'
    prefix = e14_mod.build('prefix', 19, 'cpu')
    stream = sampler()
    stream.next()
    digest = state.save(path, model=prefix, opt=torch.optim.AdamW(prefix.parameters()),
                        stream=stream, identity=IDENTITY, history=HISTORY)
    expected = stream.next()
    for arm in ('S', 'J'):
        model = e14_mod.build(arm, 20, 'cpu')
        continuation = sampler()
        interfaces = [model.encoder_en, model.decoder_en, model.encoder_es, model.decoder_es]
        hashes = list(map(weight_hash, interfaces))
        flags = [p.requires_grad for p in model.parameters()]
        with pytest.raises(ValueError, match='identity'):
            state.fork(path, model=model, identity=IDENTITY | {'step': 0}, sha256=digest)
        assert weight_hash(model.core) != weight_hash(prefix.core)
        rng = torch.get_rng_state()
        state.fork(path, model=model, identity=IDENTITY, sha256=digest, stream=continuation)
        assert torch.equal(rng, torch.get_rng_state())
        assert continuation.next() == expected
        assert weight_hash(model.core) == weight_hash(prefix.core)
        assert weight_hash(model.anchor) == weight_hash(prefix.anchor)
        assert list(map(weight_hash, interfaces)) == hashes
        assert [p.requires_grad for p in model.parameters()] == flags
    with pytest.raises(ValueError, match='fork'):
        state.fork(path, model=prefix, identity=IDENTITY, sha256=digest)
