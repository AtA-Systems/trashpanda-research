import time

import torch

from scripts.reasoning import planning as p, planning_run as run
from scripts.swaps import run as engine


def test_state_goal_only_and_controls():
    w = p.worlds(97, 'test')
    for shock in (False, True):
        ok, count, logs = p.rollout('oracle', w['x'], shock, True)
        assert ok.all()
        if not shock:
            assert torch.equal(count, w['group'])
        assert all(len(log) == n+1 and log[-1][0] == p.FINISH for n, log in zip(count.tolist(), logs))
    ok, _, _ = p.rollout('greedy', w['x'])
    assert not ok.all()
    assert (p.data(p.specs(97)[1], 'train')['y'] == -1).all()


def test_hybrid_switch_and_shared_initialization():
    nets = [p.model(s) for s in p.specs(97)]
    x = p.worlds(97, 'train')['x'][:32]
    for net in nets:
        net.load_state_dict(nets[0].state_dict())
    assert torch.equal(nets[0](x), nets[2](x))
    nets[1].updates.fill_(p.SWITCH)
    nets[2].updates.fill_(p.SWITCH)
    rl, hybrid = nets[1](x), nets[2](x)
    assert rl.ndim == 0 and torch.equal(rl, hybrid)
    assert torch.equal(rl, p.loss({}, rl, torch.zeros(len(x))))


def test_restart_sampling_and_trajectory_export():
    cfg = run.config(97)
    deadline = time.time()+600
    pilot = engine.train(p, cfg, 'cpu', deadline, 'initial')
    blob = engine.pack(dict(states=pilot, plan='pilot', seed=97))
    assert len(blob) < 10*1024**2
    engine.train(p, cfg, 'cpu', deadline, 'resume', engine.unpack(blob, 'pilot', 97))
    # A pilot checkpoint must not pass as completed research.
    cfg['test'] = run.bits.data_digest(p.worlds(97, 'test'))
    states = {}
    for spec in cfg['specs']:
        state = pilot[spec['id']]['full']
        assert state['step'] == 4
        state.update(seconds=.01, peak_allocated=None)
        states[spec['id']] = state
    # Pilot validation happens every two updates instead of every hundred.
    import pytest
    with pytest.raises(ValueError, match='Incomplete fit'):
        run.score(97, cfg, states, 'cpu')


def test_complete_fixture_exports_replayable_trajectories():
    from scripts.reasoning.planning_stats import _replay
    cfg = run.config(97)
    world = p.worlds(97, 'test')
    cfg['test'] = run.bits.data_digest(world)
    states = {}
    for spec in cfg['specs']:
        policy = p.model(spec)
        policy.updates.fill_(spec['steps'])
        states[spec['id']] = dict(current=policy.state_dict(), step=spec['steps'],
                                  history=[1.] * (spec['steps']//100), seconds=.1, peak_allocated=None)
    row = run.score(97, cfg, states, 'cpu')
    assert len(row['predictions']) == 10
    for key, traces in row['predictions'].items():
        for i, trace in enumerate(traces):
            result = _replay(trace, world['x'][i].tolist(), row['groups'][i], key.endswith('_shock'), key)
            if key.startswith('oracle'):
                assert result['optimal_successes']
