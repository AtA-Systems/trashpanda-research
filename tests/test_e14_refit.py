import random
import time
from copy import deepcopy

import pytest
import torch

from scripts import e14_lock as lock, e14_refit as fit, role_data


def _pools():
    rng = random.Random(97)
    return {s: {g: [role_data.sample(rng, g, False) for _ in range(9)]
                for g in role_data.GROUPS[:4]} for s in ('en', 'es', 'validation')}


def test_absolute_route_clock_and_fresh_decks():
    pools = _pools()
    for t in lock.refits()[:4]:
        parent = fit._parent(t)
        original = fit.Stream(pools, parent['sampler_seed'], t['size'])
        original.step = t['start']
        stream = fit._Replay(pools, t, parent)
        assert stream.seed != original.seed
        updates = 0
        for _ in range(16):
            _, src, dst = original.next()
            rows = stream.next()
            assert (rows is not None) == ((src if t['role'] == 'encoder' else dst) == t['language'])
            if rows:
                assert len(rows) == t['size']
                updates += 1
        assert updates == 8
        assert stream.step == t['start'] + 16
        points, saves = fit.checks(t)
        assert set(range(2750, t['end'], 250)) <= set(points)
        assert set(range(4000, t['end'], 2000)) <= saves
        assert max(saves) == t['end']
        with pytest.raises(ValueError, match='drift'):
            fit._parent(dict(t, updates=t['updates'] + 1))


def test_local_gradients_match_s_without_partner():
    model = fit.mod.build('S', 15000, 'cpu')
    batch = fit.worker.training_rows(0, 16, 0)
    reference = fit.mod.loss(model, 'S', batch, 'es', 'en')
    parts = []
    for name, lang in [('encoder', 'es'), ('decoder', 'en')]:
        role = model.get_submodule(name + '_' + lang)
        local = fit._loss(role, model.anchor, dict(size=16, role=name, language=lang), batch)
        params = tuple(role.parameters())
        grads = torch.autograd.grad(local, params)
        expected = torch.autograd.grad(reference, params, retain_graph=True)
        assert all(torch.equal(a, b) for a, b in zip(grads, expected, strict=True))
        parts.append(local.detach())
    torch.testing.assert_close(sum(parts), reference.detach())


@pytest.mark.parametrize('index', [0, 3])
def test_refit_publish_resume_and_load(index, tmp_path, monkeypatch):
    pools = _pools()
    t = dict(lock.refits()[index], size=16, start=1996, end=2008, updates=6, rows=96)
    parent = dict(fit._parent(lock.refits()[index]), size=16, start=t['start'], end=t['end'])
    monkeypatch.setattr(lock, 'refits', lambda: [t])
    monkeypatch.setattr(lock, 'jobs', lambda: [parent])
    model, opt, stream = fit.worker.fresh(parent, pools, 'cpu')
    stream.step = parent['end']
    base = dict(deadline=int(time.time()) + 600)
    ident = dict(base=base, trial=parent, step=stream.step)
    path = tmp_path / 'parent.pt'
    sha = fit.state.save(path, model=model, opt=opt, stream=stream, history=[], identity=ident)
    path.rename(tmp_path / (sha + '.pt'))
    request = dict(base=base, trial=t, parent=dict(identity=ident, sha=sha))
    events, receipts = [], {}

    def publish(path, sha, identity, history, initial):
        (tmp_path / (sha + '.pt')).write_bytes(path.read_bytes())
        receipts[identity['step']] = dict(identity=identity, sha=sha, history=deepcopy(history), initial=initial)

    monkeypatch.setattr(fit.worker, 'emit', lambda event, **kw: events.append((event, kw)))
    monkeypatch.setattr(fit.worker, 'publish', publish)
    rate, calls = fit.plan.rate, []

    def schedule(trial, step):
        assert trial == parent
        calls.append(step)
        return rate(trial, step)

    monkeypatch.setattr(fit.plan, 'rate', schedule)
    fit.run(request, pools, 'cpu', tmp_path)
    stream.step = t['start']
    expected = []
    while stream.step < t['end']:
        _, src, dst = stream.next()
        if (src if t['role'] == 'encoder' else dst) == t['language']:
            expected.append(stream.step)
    assert calls == expected
    points, saves = fit.checks(t)
    assert receipts.keys() == saves and 2000 in saves
    assert [e['step'] for kind, e in events if kind == 'validation'] == points
    assert events[0][1]['step'] == t['start']
    done = events[-1]
    assert done[0] == 'done' and done[1]['updates'] == 6
    assert done[1]['anchor_sha'] == fit.module_sha(model.anchor) and done[1]['parent_sha'] == sha
    terminal = receipts[t['end']]
    path = tmp_path / (terminal['sha'] + '.pt')
    fitted = fit.load_component(path, terminal['identity'], terminal['sha'], 'cpu')
    assert fitted.parent_sha == sha
    assert not fitted.training and not any(p.requires_grad for p in fitted.parameters())
    assert fit.module_sha(fitted) == done[1]['component_sha'] != fit.module_sha(fit._fresh(t, 'cpu')[0])
    assert set(fitted.state_dict()) == set(fit.state._read(path, terminal['identity'], terminal['sha'])['weights'])
    with pytest.raises(ValueError, match='SHA-256'):
        fit.load_component(path, terminal['identity'], '0' * 64, 'cpu')
    with pytest.raises(ValueError, match='Nonterminal'):
        fit.load_component(path, receipts[2000]['identity'], terminal['sha'], 'cpu')
    with pytest.raises(ValueError, match='parent'):
        fit.run(dict(request, base=dict(deadline=0)), pools, 'cpu', tmp_path)
    with pytest.raises(ValueError, match='history'):
        fit.run(dict(request, incoming=dict(receipts[2000], history=[])), pools, 'cpu', tmp_path)
    with pytest.raises(ValueError, match='boundary'):
        fit.run(dict(request, incoming=terminal), pools, 'cpu', tmp_path)
    fit.run(dict(request, incoming=receipts[2000]), pools, 'cpu', tmp_path)
    assert events[-1] == done
