"""Synthetic CPU fixtures only: no prepared data, historical runs or score inputs."""
from copy import deepcopy
from hashlib import sha256
import random

import pytest
import torch

from scripts import e14f_fit as fit, e14f_design, e14f_identity, role_data
from trashpanda.cognition.training import weight_hash


MANIFEST = 'f' * 64


def synthetic_history(job, step=None, anchor_sha='a'*64):
    """Schema-valid dummy measurements for offline evidence tests."""
    t = fit._trial(job)
    history = []
    for tick in fit._plan()['schedules'][job['stage']]['checks']:
        if tick > (job['end'] if step is None else step):
            break
        row = dict(**fit._clock(t, tick), train_loss=1., loss=.5, train_seconds=2., validation_seconds=.1,
                   train_peak_bytes=0, paired=None, all_four=None, cells={})
        if job['stage'] == 'S':
            cell = fit.e14_metrics._cell([], [], 'en')
            row.update(paired=0, all_four=0, cells={g: {'-'.join(r): deepcopy(cell) for r in fit.ROUTES}
                                                   for g in fit.e14_metrics.GROUPS})
        elif job['stage'] == 'refit':
            row['anchor_sha'] = anchor_sha
        history.append(row)
    return history


def test_signed_cadence_and_absolute_rates():
    plan = fit._plan()
    assert plan['schedules'] == {
        'prefix': dict(checks=sorted([*range(250, 2501, 250), 625, 1875]), saves=[250, 625, 1250, 1875, 2500]),
        'S': dict(checks=[4000, 6000, 8000, 10864, 12000, 14000, 16000, 17000, 19228],
                  saves=[4000, 8000, 12000, 16000, 19228]),
        'refit': dict(checks=[4000, 6000, 8000, 10864, 14000, 17000, 19228], saves=[8000, 14000, 19228]),
    }
    checks = saves = updates = 0
    for job in plan['jobs']:
        rows = synthetic_history(job)
        fit.validate_history(job, rows, job['end'])
        checks += len(rows)
        saves += len(plan['schedules'][job['stage']]['saves'])
        updates += rows[-1]['updates']
        if job['stage'] == 'refit':
            # Independent route replay: use the parent's full direction stream.
            pools = {s: {g: [()] * 8 for g in fit.e14_data.TRAIN} for s in ('en', 'es')}
            stream = fit.Stream(pools, job['routes'], 64)
            for row in rows:
                stream.step = row['step'] - 4
                routed = []
                for _ in range(4):
                    _, src, dst = stream.next()
                    if (src if job['role'] == 'encoder' else dst) == job['language']:
                        routed.append(stream.step)
                assert len(routed) == 2 and routed[-1] == row['last_update']
                arm = 'stable' if job['role'] == 'encoder' else 'baseline'
                assert row['lr'] == fit.e14e_plan.rate(dict(job, recipe=plan['recipe']), arm, routed[-1])
    assert (checks, saves, updates) == (245, 110, 263420)


def test_history_rejects_drift():
    jobs = fit._plan()['jobs']
    job = jobs[10]
    rows = synthetic_history(job)
    for change in (dict(updates=8363), dict(lr=.9), dict(loss=float('nan')), dict(train_seconds=-1.),
                   dict(step=19228.), dict(anchor_sha='b'*64), dict(routes=True), dict(extra=None)):
        with pytest.raises(ValueError):
            fit.validate_history(job, [*rows[:-1], rows[-1] | change], job['end'])
    with pytest.raises(ValueError):
        fit.validate_history(job, rows[1:], job['end'])
    with pytest.raises(ValueError):
        fit.validate_history(dict(job, seed=float(job['seed'])), rows, job['end'])
    rows = synthetic_history(jobs[1])
    rows[-1]['cells']['early']['en-es']['bits']['paired'] = 'f'*32
    with pytest.raises(ValueError):
        fit.validate_history(jobs[1], rows, jobs[1]['end'])


@pytest.fixture
def tiny(monkeypatch):
    """Shrink geometry and clocks, not the losses, optimizer, route or validation code."""
    plan = e14f_design.design()
    plan['batch'] = 16
    jobs = [plan['jobs'][i] for i in (0, 1, 10, 13)]
    plan['jobs'] = jobs
    for job in jobs:
        prefix = job['stage'] == 'prefix'
        job.update(start=0 if prefix else 4, end=4 if prefix else 16,
                   updates=4 if prefix else 6 if job['stage'] == 'refit' else 12)
        ticks = [2, 4] if prefix else [8, 16]
        plan['schedules'][job['stage']] = dict(checks=ticks.copy(), saves=ticks)
    monkeypatch.setattr(fit, '_plan', lambda: plan)
    resolve = fit.e14_mod.resolve
    monkeypatch.setattr(fit.e14_mod, 'resolve', lambda name, args: resolve(name, dict(
        args, internal_width=32, ffn_width=64, working_slots=8, wire=dict(width=32, answer_slots=4, top_k=1))))
    groups = fit.e14_metrics.GROUPS
    monkeypatch.setattr(fit.e14_data, 'TRAIN', dict.fromkeys(groups, 5))
    monkeypatch.setattr(fit.e14_metrics, 'WORLDS', 2)
    rng = random.Random(314)
    pools = {s: {g: [role_data.sample(rng, g, False) for _ in range(5)] for g in groups} for s in ('en', 'es')}
    pools['validation'] = {g: [role_data.intervene(rng, role_data.sample(rng, g, False))
                               for _ in range(2)] for g in groups}

    return jobs, pools


class Interrupted(Exception):
    pass


def _run(job, pools, root, parent_sha, *, interrupt=False, resume=None):
    receipts = []

    def publish(path, sha, identity, history, modules, certificate):
        step = identity['step']
        assert path == root / (sha + '.pt') and sha256(path.read_bytes()).hexdigest() == sha
        assert identity == dict(job=job, manifest_sha=MANIFEST, step=step, parent_sha=parent_sha)
        fit.validate_history(job, history, step)
        e14f_identity.check_modules(job, modules)
        if job.get('role') == 'encoder' and step == job['end']:
            binding = e14f_identity.binding(job, MANIFEST, sha, parent_sha, history[-1]['anchor_sha'], modules)
            assert certificate == dict(**binding, local=certificate['local'])
            e14f_identity.gate(certificate['local'])
        else:
            assert certificate is None
        receipts.append((step, sha))
        if interrupt:
            raise Interrupted

    try:
        fit.run(job, MANIFEST, pools, root, 'cpu', parent_sha, resume, publish, lambda: None)
    except Interrupted:
        assert interrupt and len(receipts) == 1
        return receipts[0]
    assert not interrupt
    assert [s for s, _ in receipts] == [s for s in fit._plan()['schedules'][job['stage']]['saves']
                                       if resume is None or s > resume[0]]
    return receipts[-1]


def _payload(root, receipt):
    return torch.load(root / (receipt[1] + '.pt'), weights_only=True, map_location='cpu')


def test_sparse_dense_and_interrupted_restore(tiny, tmp_path, monkeypatch):
    jobs, pools = tiny
    original = fit._update
    trace = []

    def traced(t, model, opt, stream, anchor):
        modes = tuple(m.training for m in model.modules())
        assert all(modes)
        old = stream.next
        batch = []

        def draw():
            batch.append(old())
            return batch[0]

        stream.next = draw
        result = original(t, model, opt, stream, anchor)
        stream.next = old
        trace.append((stream.step, batch, modes, result, opt.param_groups[0]['lr'], fit.state._rng(model)))
        return result

    monkeypatch.setattr(fit, '_update', traced)
    terminals = {}
    for job in jobs:
        parent = terminals.get(job['parent'])
        if job.get('role') == 'encoder':
            # The separate terminal certificate needs 32 validation quartets per group.
            rng = random.Random(42)
            for g, rows in pools['validation'].items():
                rows.extend(role_data.intervene(rng, role_data.sample(rng, g, False)) for _ in range(30))
            slice_rows = {g: [q[:2] for q in rows] for g, rows in pools['validation'].items()}
            monkeypatch.setattr(e14f_identity, 'SLICE', e14f_identity.digest(slice_rows))
        trace.clear()
        receipt = _run(job, pools, tmp_path, parent)
        terminals[job['key']] = receipt[1]
        sparse = _payload(tmp_path, receipt)
        model, history = fit.load(job, MANIFEST, tmp_path, 'cpu', parent, *receipt)
        assert history == sparse['history'] and not model.training
        assert not any(p.requires_grad for p in model.parameters())
        if job['stage'] == 'prefix':
            frozen = weight_hash(model.core), weight_hash(model.anchor)
        elif job['stage'] == 'S':
            assert frozen == (weight_hash(model.core), weight_hash(model.anchor))
        else:
            assert all(row['anchor_sha'] == frozen[1] for row in history)
        reference = trace.copy()
        schedule = fit._plan()['schedules'][job['stage']]
        for dense in (True, False):
            trace.clear()
            if dense:
                sparse_schedule = schedule.copy()
                dense_ticks = [1, 2, 3, 4] if job['stage'] == 'prefix' else [8, 12, 16]
                schedule.update(checks=dense_ticks, saves=dense_ticks)
                other = _run(job, pools, tmp_path, parent)
                schedule.update(sparse_schedule)
            else:
                point = _run(job, pools, tmp_path, parent, interrupt=True)
                random.seed(999)
                torch.manual_seed(999)
                other = _run(job, pools, tmp_path, parent, resume=point)
            replay = _payload(tmp_path, other)
            assert fit.state._same(reference, trace)
            for key in ('weights', 'optimizer', 'rng', 'layout', 'stream', 'fingerprint'):
                assert fit.state._same(sparse[key], replay[key]), key
            assert sparse['history'][-1]['loss'] == replay['history'][-1]['loss']
        with pytest.raises(ValueError, match='completed'):
            _run(job, pools, tmp_path, parent, resume=receipt)


def test_strict_checkpoint_and_stop(tiny, tmp_path):
    jobs, pools = tiny
    job = jobs[0]

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        fit.run(job, MANIFEST, pools, tmp_path, 'cpu', None, None, None, stop)
    assert not list(tmp_path.iterdir())
    point = _run(job, pools, tmp_path, None, interrupt=True)
    with pytest.raises(ValueError, match='identity'):
        fit.load(job, 'a'*64, tmp_path, 'cpu', None, *point)
    with pytest.raises(ValueError, match='boundary'):
        fit.load(job, MANIFEST, tmp_path, 'cpu', None, 1, point[1])
    for key in ('stream', 'layout', 'optimizer', 'rng', 'weights', 'history'):
        state = _payload(tmp_path, point)
        if key == 'stream':
            state[key]['epochs']['en', 'early'] += 1
        elif key == 'layout':
            state[key]['groups'][0].reverse()
        elif key == 'optimizer':
            next(iter(state[key]['state'].values()))['step'].add_(1)
        elif key == 'rng':
            state[key]['cpu'][0] ^= 1
        elif key == 'weights':
            next(iter(state[key].values())).add_(1)
        else:
            state[key][0]['updates'] = True
        path = tmp_path / 'bad.pt'
        torch.save(state, path)
        sha = sha256(path.read_bytes()).hexdigest()
        path.rename(tmp_path / (sha + '.pt'))
        with pytest.raises(ValueError):
            fit.load(job, MANIFEST, tmp_path, 'cpu', None, point[0], sha)
    (tmp_path / (point[1]+'.pt')).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA-256'):
        _run(job, pools, tmp_path, None, resume=point)
