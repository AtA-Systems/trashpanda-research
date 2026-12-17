import json
import random

import pytest
import torch

from scripts import e14h_fit as fit


def test_synthetic_cpu(tmp_path):
    rng = random.getstate(), torch.get_rng_state()
    report = fit.preflight('cpu', tmp_path)
    assert report['device'] == 'cpu' and not list(tmp_path.iterdir())
    assert set(report['arms']) == {'keep-hold', 'fresh-hold'}
    assert all(x['bitwise'] and x['resume'] for x in report['arms'].values())
    assert random.getstate() == rng[0] and torch.equal(torch.get_rng_state(), rng[1])
    json.dumps(report, allow_nan=False)


def test_bridge_excluded_and_odd_observation():
    early = fit.design.plan()['jobs'][4]
    pools = {s: {g: [[object(), object()] for _ in range(11)] for g in reversed(fit.GROUPS)}
             for s in ('en', 'es')}
    trial = dict(start=2500, seed=early['seed'], size=64, language=early['language'], role='encoder')
    stream = fit.e14_refit._Replay(pools, trial, dict(sampler_seed=early['routes']))
    while stream.step < early['origin']:
        stream.next()
    bridge = fit._Deck(early, pools, 2500)
    bridge.boundary(stream, early['origin'])
    for _ in range(fit.design.BRIDGE):
        bridge.draw(stream)
    bridge.boundary(stream, fit.HORIZON, drain=True)
    terminal = fit._Deck(early, pools, 2500)
    terminal.boundary(stream, fit.HORIZON)
    assert terminal.digest.hexdigest() == bridge.digest.hexdigest() == fit.hashlib.sha256().hexdigest()
    for _ in range(fit.design.HOLD):
        bridge.draw(stream)
    assert fit.HORIZON + 2*fit.design.HOLD - 1 <= stream.step < fit.HORIZON + 2*fit.design.HOLD + 2
    bridge.draw(stream)
    tick = fit.HORIZON + 2*(fit.design.HOLD+1)
    bridge.boundary(stream, tick, drain=True)
    terminal.boundary(stream, tick)
    assert terminal.digest.hexdigest() == bridge.digest.hexdigest()


def test_boundary_and_stop(tmp_path):
    job = dict(fit.design.plan()['jobs'][0], saves=[2, 4])
    with fit.e14g_fit._math('cpu'):
        model = fit._fixture(job, 'cpu')
        with pytest.raises(InterruptedError):
            model.train(model.stream.pools, tmp_path, None, lambda: True, None)
        assert model.stream.step == fit.HORIZON
        model = fit._fixture(job, 'cpu')
        saved = []
        meta = model.train(model.stream.pools, tmp_path, lambda *args: saved.append(args), lambda: False, None)
        assert [m['step'] for _, _, m in saved] == [2, 4]
        assert model.stream.step == fit.HORIZON+8
        assert meta['history'][0]['grad_norm'] is None
        assert meta['history'][-1]['by_label']['early']['l7'] == {'n': 0, 'mse': None}
        path, sha, record = saved[-1]
        restored = fit._fixture(job, 'cpu')
        with pytest.raises(ValueError, match='boundary'):
            restored.restore(path, sha, [2])
        with pytest.raises(ValueError, match='SHA'):
            restored.restore(path, '0'*64, [4])
        assert restored.restore(path, sha, [4]) == json.loads(json.dumps(record, sort_keys=True))
        restored.stream._epochs['es', 'early'] += 1
        with pytest.raises(ValueError, match='Sampler'):
            restored.deck.boundary(restored.stream, fit.HORIZON+8)
