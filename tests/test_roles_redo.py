import random
from copy import deepcopy

from scripts import role_data, run_roles_redo as redo
from trashpanda.cognition.training import weight_hash


def test_gate():
    point = {i: dict(loss=.2, both=dict(one=.995, variables=1)) for i in range(6)}
    curve = [deepcopy(point) for _ in range(3)]
    assert redo.ready(curve) and not redo.ready(curve[:2])
    curve[0][5]['loss'] = .3
    assert not redo.ready(curve)
    curve[0][5]['loss'] = .2
    curve[1][0]['both']['one'] = .98
    assert not redo.ready(curve)


def test_fresh_pair():
    rng = random.Random(44)
    pairs = [role_data.sample(rng, g, False) for g in role_data.GROUPS[:4] for _ in range(2)]
    hashes = []
    for _, (model, opt, params, initial) in redo.fresh(44, redo.vocabulary()):
        hashes.append(initial)
        assert not opt.state
        redo.update(model, opt, params, redo.rows(pairs), audit=True)
        trained = weight_hash(model)
        assert trained != initial
        result = redo.validate(model, {'one': pairs[:2], 'variables': pairs[-2:]})
        assert result['loss'] > 0 and weight_hash(model) == trained
    assert len(hashes) == 2 and hashes[0] == hashes[1]


def test_checkpoint_replay(tmp_path):
    redo.pilot(tmp_path / 'fixture', redo.vocabulary(), 'cpu', False)


def test_resume_preserves_curve_and_seals(tmp_path):
    import pytest
    import torch
    from trashpanda.cognition.artifacts import write_json
    vocab = redo.vocabulary()
    key, fit = next(redo.fresh(44, vocab))
    rng = random.Random(93)
    pairs = [role_data.sample(rng, g, False) for g in role_data.GROUPS[:4] for _ in range(2)]
    redo.update(*fit[:3], redo.rows(pairs))
    for state in fit[1].state.values():
        state['step'].fill_(redo.INTERVAL)
    plan = dict(files={'scripts/redo_data.py': 'fixture'}, seeds=[44])
    curve = [{key: dict(step=redo.INTERVAL)}]
    for name, value in [('plan', plan), ('curve', curve), ('seals', {key: weight_hash(fit[0])})]:
        write_json(tmp_path / f'{name}.json', value)
    files = {p.name: redo.digest(p) for p in tmp_path.glob('*.json')}
    write_json(tmp_path / 'complete.json', dict(step=redo.INTERVAL, status='inconclusive', files=files, seconds=1))
    redo.save_fit(tmp_path / f'{key}.pt', fit, redo.INTERVAL, files['plan.json'])
    fits = dict([next(redo.fresh(44, vocab))])
    assert redo.resume_fits(tmp_path, fits, plan) == curve
    assert all(torch.equal(a['exp_avg'], b['exp_avg']) for a,b in zip(
        fit[1].state.values(), fits[key][1].state.values(), strict=True))
    with pytest.raises(ValueError, match='seeds'):
        redo.resume_fits(tmp_path, fits, dict(plan, seeds=[1]))
    (tmp_path / 'curve.json').write_text('[]')
    with pytest.raises(ValueError, match='Invalid'):
        redo.resume_fits(tmp_path, fits, plan)
