import hashlib
import json

import pytest
import torch

from scripts import e14g_fit as fit


def test_preflight(tmp_path):
    report = fit.preflight('cpu', tmp_path)
    assert set(report['arms']) == set(fit.design.ARMS)
    assert all(r['resume'] for r in report['arms'].values())
    assert all(r['rollback'] for r in report['arms'].values())
    assert not list(tmp_path.iterdir())


def test_schedule_reset_and_deck():
    source, _, pools = fit._synthetic('cpu', 'es')
    jobs = fit.design.plan()['jobs'][:3]
    for j in jobs:
        assert [fit._rate(j, n) for n in (1, 64, 544, 1024)] == pytest.approx(
            [j['peak']/64, j['peak'], j['peak']/2, 0])
    reset = fit._Fit(jobs[1], source, 1)
    assert torch.equal(reset.row, torch.randn(256, generator=torch.Generator().manual_seed(18000))*.02)
    assert list(reset.params) == ['row'] and reset.row.is_leaf
    decks = [fit._Deck(pools, j, 'es') for j in jobs]
    ref = fit.Stream(pools, 118000, 64)
    digest = hashlib.sha256()
    for _ in range(5):
        ids = [ref._draw(('es', g)) for g in ('one', 'early', 'late', 'variables')]
        digest.update((json.dumps(['es', ids], separators=(',', ':'))+'\n').encode())
        expected = [row for g, group in zip(fit.design.TASKS, ids) for i in group for row in pools['es'][g][i]]
        for deck in decks:
            assert deck.batch() == expected and deck.digest.hexdigest() == digest.hexdigest()


def test_only_row_receives_selected_objective():
    source, anchor, pools = fit._synthetic('cpu', 'en')
    job = fit.design.plan()['jobs'][12]
    trial = fit._Fit(job, source, 17)
    rows = fit._Deck(pools, job, 'en').batch()
    with fit._math('cpu'):
        independent = trial.materialize()
        independent.queries.requires_grad_(True)
        _, mse, valid, logits = fit.e14e_sweep.forward(independent, anchor, {'language': 'en'}, rows)
        loss = mse[:, 17].mean() + torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, 17], valid[:, 17].float())
        loss.backward()
        trial.update(anchor, 'en', rows, 1)
    torch.testing.assert_close(trial.row.grad, independent.queries.grad[17])
    assert not torch.equal(trial.row, source.queries[17])
    assert all(p.grad is None for p in trial.role.parameters())
    assert fit.weight_hash(trial.role) == fit.weight_hash(source)


def test_guard_and_verified_load(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, 'CHECKS', (0, 1, 2))
    source, anchor, pools = fit._synthetic('cpu', 'es')
    job = fit.design.plan()['jobs'][0]
    identity = {'synthetic': True}
    args = (job, identity, source, anchor, 'es', 1, pools, tmp_path)
    saves = []
    calls = iter([False, True])
    with pytest.raises(InterruptedError):
        fit.run(*args, lambda *a: saves.append(a), lambda: next(calls))
    (path, sha, meta), = saves
    assert meta['step'] == 1 and [e['step'] for e in meta['history']] == [0, 1]
    model, verified = fit.load(job, identity, source, 1, path, sha)
    assert verified == meta and fit.weight_hash(model) == meta['component_sha']
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match='identity'):
        fit.load(job, {'synthetic': 1}, source, 1, path, sha)
    with pytest.raises(ValueError, match='SHA'):
        fit.load(job, identity, source, 1, path, '0'*64)
    with pytest.raises(ValueError, match='slot'):
        fit.load(job, identity, source, 17, path, sha)
    with torch.no_grad():
        anchor.input_projection.bias.add_(1)
    with pytest.raises(ValueError, match='resume'):
        fit.run(*args, None, None, (path, sha))
    pools['validation']['one'].append([])
    with pytest.raises(ValueError, match='S only'):
        fit.run(*args, None, None)
