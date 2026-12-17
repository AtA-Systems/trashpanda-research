"""Read-only 14H origins. The caller pins the G1 + early manifest and pool bytes.

CPU inspection allows different installed torch/CUDA, transformers and Python
versions, not different receipt versions, optimizer fields, or RNG bytes. It
checks the original single-device Philox seed/offset without applying CUDA RNG.
GPU restores require the original environment and a live device round trip.
"""
from importlib import metadata
import platform
import random
import struct

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts import (e14_confirmation, e14_data, e14_lock, e14_plan, e14_refit,
                     e14_state as state, e14e_sweep, e14f_fit as fit,
                     e14f_identity as identity, e14h_design as design)
from scripts.e14f_identity import require, same
from scripts.e14_profile import fingerprint
from trashpanda.cognition.training import weight_hash

F_MANIFEST = '86763008178a232fe13fd10464d0a55d842b4397643c531b18d3b81f41a3dfab'


def _environment(device):
    try:
        transformers = metadata.version('transformers')
    except metadata.PackageNotFoundError:
        transformers = None
    env = [str(torch.__version__), torch.version.cuda, transformers, platform.python_version()]
    require(device.type in ('cpu', 'cuda') and torch.get_default_dtype() == torch.float32,
            'Expected CPU or CUDA FP32')
    if device.type == 'cuda':
        require(env == e14_lock.ENV and torch.cuda.device_count() == 1 and device.index in (None, 0),
                'Original CUDA environment required')
    return env


def _rng(model, seed, saved):
    device = next(model.parameters()).device
    philox = torch.tensor(list(struct.pack('<QQ', seed, 0)), dtype=torch.uint8)
    expected = dict(python=random.Random(seed).getstate(),
                    cpu=torch.Generator().manual_seed(seed).get_state(), cuda=[philox])
    require(state._same(saved, expected), 'Original RNG mismatch')
    if device.type == 'cuda':
        require(state._same(torch.Generator(device=device).manual_seed(seed).get_state(), philox),
                'CUDA generator format drift')
        torch.cuda.set_rng_state_all(saved['cuda'])
    else:
        expected['cuda'] = []
    random.setstate(saved['python'])
    torch.set_rng_state(saved['cpu'])
    require(state._same(state._rng(model), expected), 'Live RNG mismatch')


def _d_history(t, parent, history, step, anchor, parent_sha, model):
    refit = t['stage'] == 'refit'
    if refit:
        checks = e14_refit.checks(t)[0]
        replay = fit._stream(t, {s: {g: [()] * n for g, n in e14_data.TRAIN.items()}
                                 for s in ('en', 'es')})
        updates = last = 0
    else:
        group = [j for j in e14_lock.jobs() if (j['seed'], j['endpoint']) == (t['seed'], t['endpoint'])]
        checks = e14_confirmation.checks(group)['S'][0]
        updates, last = step - t['start'], step
    same([r['step'] for r in history], [s for s in checks if s <= step], '14D history gap')
    for row in history:
        fields = dict(step=row['step'])
        for k in ('loss', 'train_loss', 'train_seconds', 'validation_seconds'):
            require(type(row[k]) is float and row[k] >= 0, '14D history metric')
            fields[k] = row[k]
        if refit:
            while replay.step < row['step']:
                if replay.next() is not None:
                    updates += 1
                    last = replay.step
            fields.update(updates=updates, paired=None, all_four=None, parent_sha=parent_sha,
                          anchor_sha=anchor, tokenizer_sha=model.tokenizer.identity,
                          component_sha=identity.sha(row['component_sha']))
        else:
            fields.update(parity=False, cells=row['cells'], train_peak_bytes=row['train_peak_bytes'],
                          **fit._validation_counts(row['cells']))
        same(row, fields, '14D history mismatch')
    if refit:
        e14_refit._verify_role(model, history[-1])
        require(updates == (step-t['start'])//2, '14D exposure mismatch')
    return dict(updates=updates, lr=e14_plan.rate(parent, last))


def _restore(t, model, opt, saved, clock, pools):
    require(state._same(state._layout(model, opt), saved['layout']), 'Parameter mapping mismatch')
    state._weights(model, saved['weights'])
    fit._optimizer(t, model, opt, clock, saved['optimizer'])
    for entry in saved['optimizer']['state'].values():
        require((entry['exp_avg_sq'] >= 0).all().item(), 'Negative second moment')
    opt.load_state_dict(saved['optimizer'])
    require(state._same(opt.state_dict(), saved['optimizer']) and
            fingerprint(model, opt) == saved['fingerprint'], 'Live optimizer or fingerprint mismatch')
    for param, moments in opt.state.items():
        require(all(moments[k].device == param.device for k in ('exp_avg', 'exp_avg_sq'))
                and moments['step'].device.type == 'cpu', 'AdamW device drift')
    fit._verify_stream(t, saved)
    stream = fit._stream(t, pools)
    state._resume_stream(stream, saved)
    _rng(model, t['seed'], saved['rng'])
    return stream


def _read(inputs, manifest, trial, parent, step, pools, device, anchor=None):
    refit = anchor is not None
    key = trial['key'] + ('-14000' if step == 14000 else '')
    rec = manifest[key]
    parent_rec = manifest[parent['key']]
    old = 'stage' not in trial
    if old:
        base = parent_rec['identity']['base']
        e14_lock.check_base(base)
        ident = dict(trial=trial, base=base, step=step)
        t = dict(trial, stage='refit' if refit else 'S', recipe=parent['recipe'],
                 deck=100000+trial['seed'], routes=parent['sampler_seed'])
    else:
        ancestor = parent_rec['sha'] if refit else rec['identity']['parent_sha']
        ident = fit._identity(trial, F_MANIFEST, ancestor, step)
        t = fit._trial(trial)
    same(rec['identity'], ident, 'Wrong original identity')
    saved = state._read(inputs/key/'state.pt', ident, identity.sha(rec['sha']))
    require(set(saved) == {'identity','layout','weights','optimizer','stream','history','rng','fingerprint'},
            'Unexpected checkpoint fields')
    history = saved['history']
    if not (old and refit):
        require(all(type(r['train_peak_bytes']) is int and r['train_peak_bytes'] > 0 for r in history),
                'Expected original CUDA training history')
    model, opt = fit._fresh(t, device)
    if old:
        state._weights(model, saved['weights'])
        clock = _d_history(t, parent, history, step, e14_refit.module_sha(anchor) if refit else None,
                           parent_rec['sha'], model)
    else:
        fit.validate_history(trial, history, step)
        clock = history[-1]
        if refit:
            require(clock['anchor_sha'] == weight_hash(anchor), '14F Anchor drift')
    stream = _restore(t, model, opt, saved, clock, pools)
    modules = identity.modules(t, model)
    if step == trial['end']:
        if not old or 'history_sha' in rec:
            same(e14_lock.digest(history), rec['history_sha'], 'History digest mismatch')
        if not old or 'modules' in rec:
            same(modules, rec['modules'], 'Module digest mismatch')
    return model, opt, stream, history, saved['fingerprint']


def _open(inputs, manifest, job, pools, device):
    require(any(state._same(job, j) for j in design.plan()['jobs']), 'Unknown 14H job')
    require(set(pools) == {'en','es','validation'}, 'Expected only non-test pools')
    env = _environment(torch.device(device))
    trials = {j['key']: j for j in e14_lock.jobs()+e14_lock.refits()+fit._plan()['jobs']}
    parent, trial = trials[job['parent']], trials[job['input']]
    model = _read(inputs, manifest, parent, parent, parent['end'], pools, device)[0]
    model.eval().requires_grad_(False)

    def read(step):
        return _read(inputs, manifest, trial, parent, step, pools, device, model.anchor)

    return model, read, env


def load(inputs, manifest, job, pools, device):
    """Return live original state. Only the caller may reset AdamW on fresh arms."""
    parent, read, _ = _open(inputs, manifest, job, pools, device)
    role, opt, stream, history, _ = read(job['origin'])
    if job['origin'] == 14000:
        terminal = read(19228)[3]
        same(history, terminal[:len(history)], 'Early history is not the original prefix')
    return parent, role.train(), opt, stream


def verify(inputs, manifest, job, pools, device):
    """Verify both checkpoints per source; caller compares terminal local to pinned G1."""
    parent, read, env = _open(inputs, manifest, job, pools, device)
    early, _, bridge, prefix, early_fp = read(14000)
    role, opt, stream, history, terminal_fp = read(19228)
    same(prefix, history[:len(prefix)], 'Early history is not the original prefix')
    count = 0
    while bridge.step < stream.step:
        count += bridge.next() is not None
    require(count == design.BRIDGE and state._same(bridge.state_dict(), stream.state_dict()),
            'Early sampler failed to reach terminal')
    identity.check_slice(pools)
    rng = state._rng(role)
    with sdpa_kernel(SDPBackend.MATH):
        local = e14e_sweep.local(role.eval(), parent.anchor, job, pools)
    identity.gate(local)
    require(state._same(state._rng(role), rng) and fingerprint(role, opt) == terminal_fp,
            'Screen changed live state')
    return dict(input=job['input'], parent_sha=weight_hash(parent), anchor_sha=weight_hash(parent.anchor),
                component_sha=weight_hash(role), early_component_sha=weight_hash(early),
                tokenizer=role.tokenizer.identity, local=local, environment=env, original_env=e14_lock.ENV,
                cuda_rng_applied=torch.device(device).type == 'cuda', bridge_updates=count,
                early_history_sha=e14_lock.digest(prefix), history_sha=e14_lock.digest(history),
                early_fingerprint=early_fp, fingerprint=terminal_fp,
                files={k: manifest[k]['sha'] for k in (job['parent'], job['input'], job['input']+'-14000')})
