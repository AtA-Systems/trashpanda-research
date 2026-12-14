import time

import torch
from torch.nn import functional as F

from scripts.reasoning import autonomy as a, autonomy_run as run
from scripts.swaps import run as engine


class Expert:
    def __call__(self, x):
        s, u, v, op, r = x.unbind(1)
        action = torch.where(u == v, a.FINISH, op)
        return torch.cat([F.one_hot(t, n).float() for t, n in
                          zip((action, s, r, 9-s), a.HEADS)], 1)


def test_loop_no_depth_or_labels_and_correct_stop():
    w = a.test_data(97)
    models = dict(core=Expert(), decoder=lambda x: F.one_hot(x, 10))
    for mode in ('adaptive', 'oracle'):
        answer, log = a.rollout(models, w['instruction'], w['table'], mode)
        assert torch.equal(answer, w['y'])
        assert torch.equal(log[:, :9, :3], w['expert'])
        assert (log[:, 9:] == -1).all()
    broken, _ = a.rollout(models, w['instruction'], w['table'], 'corrupt_first')
    assert (broken[w['group'] > 0] != w['y'][w['group'] > 0]).any()
    assert (broken[w['group'] == 0] == w['y'][w['group'] == 0]).all()


def test_timeout_is_not_an_answer():
    w = a.test_data(97)
    def loop(x):
        scores = Expert()(x)
        scores[:, a.THINK] = 2
        return scores
    pred, log = a.rollout({'core': loop}, w['instruction'][:5], w['table'][:5], 'adaptive')
    assert (pred == -1).all() and (log[:, :, 0] == a.THINK).all()
    assert log.shape == (5, a.LIMIT, 4)


def test_restart_and_export():
    cfg = run.config(97)
    deadline = time.time()+600
    initial = engine.train(a, cfg, 'cpu', deadline, 'initial')
    blob = engine.pack(dict(states=initial, plan='fixture', seed=97))
    assert len(blob) < 10 * 1024**2
    engine.train(a, cfg, 'cpu', deadline, 'resume', engine.unpack(blob, 'fixture', 97))
    nets = {s['id']: engine.selected(a, s, initial[s['id']]['full'], 'cpu') for s in cfg['specs']}
    w = a.test_data(97)
    out = a.evaluate(97, nets, {k: w[k] for k in ('tokens', 'instruction', 'table')})
    assert set(out) == {*a.CONDITIONS, 'trace'}
    assert out['trace'].shape == (4096, a.LIMIT, 4)
