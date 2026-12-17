"""Synthetic single-CUDA receipts, constructed and verified entirely on CPU."""
from hashlib import sha256
import json
import random

import pytest
import torch

from scripts import e14h_origin as origin, role_data
from scripts.e14h_origin import design, e14_lock, e14_refit, fit, state, weight_hash


def _write(root, key, saved):
    path = root/key/'state.pt'
    path.parent.mkdir(exist_ok=True)
    torch.save(saved, path)
    return sha256(path.read_bytes()).hexdigest()


def _receipts(root, job, pools):
    old = job['input'].startswith('14D')
    jobs = {j['key']: j for j in e14_lock.jobs()+e14_lock.refits()+fit._plan()['jobs']}
    parent = jobs[job['parent']]
    base = dict(phase='PC', start=e14_lock.START, deadline=e14_lock.DEADLINE, env=e14_lock.ENV,
                software=e14_lock.SOFTWARE, pools=e14_lock.POOLS, revision='a'*40, archive='b'*64)
    manifest = {}
    cell = fit.e14_metrics._cell([], [], 'en')
    cells = {g: {'-'.join(r): cell for r in fit.ROUTES} for g in fit.e14_metrics.GROUPS}
    for trial in (parent, jobs[job['input']]):
        refit = trial != parent
        stage = 'refit' if refit else 'S'
        if old:
            t = dict(trial, stage=stage, recipe=parent['recipe'], deck=100000+trial['seed'], routes=job['routes'])
            group = [j for j in e14_lock.jobs() if j['seed'] == parent['seed'] and j['endpoint'] == 'C']
            checks = e14_refit.checks(trial)[0] if refit else origin.e14_confirmation.checks(group)['S'][0]
        else:
            t = fit._trial(trial)
            checks = fit._plan()['schedules'][stage]['checks']
        model, opt = fit._fresh(t, 'cpu')
        if not refit:
            anchor = model.anchor
        seed = trial['seed']
        stream = fit._stream(t, pools)
        history, updates, last = [], 0, 0
        for step in checks:
            while stream.step < step:
                if stream.next() is not None:
                    last = stream.step
                    updates += 1
            row = dict(step=step, train_seconds=1., validation_seconds=.5, loss=.3, train_loss=.4,
                       paired=None, all_four=None)
            if old and refit:
                row.update(updates=updates, parent_sha=manifest[parent['key']]['sha'],
                           component_sha=e14_refit.module_sha(model), anchor_sha=e14_refit.module_sha(anchor),
                           tokenizer_sha=model.tokenizer.identity)
            else:
                row.update(train_peak_bytes=1, cells={})
                if old:
                    row.update(parity=False)
                else:
                    row.update(fit._clock(t, step))
                if refit:
                    row.update(anchor_sha=weight_hash(anchor))
                else:
                    row.update(paired=0, all_four=0, cells=cells)
            history.append(row)
            if step != 19228 and not (refit and step == 14000):
                continue
            if old:
                ident = dict(trial=trial, base=base, step=step)
                lr = origin.e14_plan.rate(parent, last)
            else:
                ancestor = manifest[parent['key']]['sha'] if refit else 'd'*64
                ident = fit._identity(trial, origin.F_MANIFEST, ancestor, step)
                lr = row['lr']
            opt.param_groups[0]['lr'] = lr
            for p in opt.param_groups[0]['params']:
                opt.state[p] = dict(step=torch.tensor(float((step-2500)//2)), exp_avg=torch.ones_like(p),
                                    exp_avg_sq=torch.ones_like(p))
            rng = dict(python=random.Random(seed).getstate(), cpu=torch.Generator().manual_seed(seed).get_state(),
                       cuda=[torch.tensor(list(seed.to_bytes(16, 'little')), dtype=torch.uint8)])
            saved = dict(identity=ident, history=history, weights=model.state_dict(), optimizer=opt.state_dict(),
                         layout=state._layout(model, opt), rng=rng, stream=stream.state_dict(),
                         fingerprint=origin.fingerprint(model, opt))
            key = trial['key'] + ('-14000' if step == 14000 else '')
            rec = dict(identity=ident, sha=_write(root, key, saved))
            if not old and step == 19228:
                rec.update(history_sha=e14_lock.digest(history), modules=origin.identity.modules(t, model))
            manifest[key] = rec
    return manifest


@pytest.fixture(scope='module', params=['14D-15001', '14F-refit-17108'])
def sample(request, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        resolve = fit.e14_mod.resolve
        patch.setattr(fit.e14_mod, 'resolve', lambda name, args: resolve(name, dict(
            args, internal_width=32, ffn_width=64, working_slots=8, wire=dict(width=32, answer_slots=4, top_k=1))))
        root = tmp_path_factory.mktemp('origins')
        rng = random.Random(91)
        pools = {s: {g: [()] * n for g, n in fit.e14_data.TRAIN.items()} for s in ('en', 'es')}
        pools['validation'] = {g: [role_data.intervene(rng, role_data.sample(rng, g, False))
                                   for _ in range(32)] for g in fit.e14_data.TRAIN}
        patch.setattr(origin.identity, 'SLICE', e14_lock.digest(
            {g: [q[:2] for q in rows] for g, rows in pools['validation'].items()}))
        jobs = {j['arm']:j for j in design.plan()['jobs'] if j['input'] == request.param}
        yield root, _receipts(root, jobs['early-hold'], pools), jobs, pools


def test_original_roundtrip(sample):
    root, manifest, jobs, pools = sample
    report = origin.verify(root, manifest, jobs['keep-hold'], pools, 'cpu')
    json.dumps(report, allow_nan=False)
    assert report['bridge_updates'] == design.BRIDGE and not report['cuda_rng_applied']
    for arm in ('fresh-cosine', 'early-hold'):
        job = jobs[arm]
        parent, role, opt, stream = origin.load(root, manifest, job, pools, 'cpu')
        assert parent.config.device == 'cpu' and not parent.training and role.training
        assert not any(p.requires_grad for p in parent.parameters())
        assert all(p.requires_grad for p in role.parameters())
        assert stream.step == job['origin'] and isinstance(stream, e14_refit._Replay)
        assert all(opt.state[p]['step'].item() == (stream.step-2500)//2 for p in role.parameters())
        assert random.getstate() == random.Random(job['seed']).getstate()
        assert torch.equal(torch.get_rng_state(), torch.Generator().manual_seed(job['seed']).get_state())
        assert weight_hash(role) == report['component_sha']


def test_rehashed_tampering(sample, tmp_path):
    root, manifest, jobs, pools = sample
    job = jobs['early-hold']
    key = job['input']+'-14000'
    for k in (job['parent'], job['input']):
        (tmp_path/k).symlink_to(root/k, target_is_directory=True)
    for field in ('clock','mapping','rng','stream','history','moment'):
        saved = torch.load(root/key/'state.pt', weights_only=True)
        if field == 'clock':
            saved['optimizer']['state'][0]['step'].add_(1)
        elif field == 'mapping':
            saved['layout']['groups'][0].reverse()
        elif field == 'rng':
            saved['rng']['cuda'][0] = torch.zeros(17, dtype=torch.uint8)
        elif field == 'stream':
            saved['stream']['epochs'][('en','early')] += 1
        elif field == 'history':
            saved['history'][0]['train_loss'] += .1
        else:
            saved['optimizer']['state'][0]['exp_avg'].add_(1)
        rec = dict(manifest[key], sha=_write(tmp_path, key, saved))
        with pytest.raises(ValueError):
            origin.load(tmp_path, manifest | {key:rec}, job, pools, 'cpu')
