"""14F v2 fit boundaries. Only the supplied training and validation pools are used."""
from copy import deepcopy
from functools import cache
import hashlib
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts import (e14_data, e14_lock, e14_metrics, e14_mod, e14_refit, e14_state as state,
                     e14_worker, e14e_plan, e14e_sweep, e14f_design)
from scripts.e14_profile import ROUTES, fingerprint
from scripts.e14_stream import Stream
from trashpanda.cognition.training import weight_hash


@cache
def _plan():
    plan = e14f_design.design()
    if e14_lock.digest(plan) != 'e8ef36783407c849570fe17a96ab997282a87273ad646b58c924fe8aec237ea3':
        raise ValueError('Changed 14F v2 plan')
    return plan


def _trial(job):
    plan = _plan()
    if not any(state._same(job, t) for t in plan['jobs']):
        raise ValueError('Unexpected 14F job')
    # Historical helper arguments are never part of the checkpoint identity.
    return dict(job, arm=job['stage'], recipe=plan['recipe'], size=plan['batch'])


def _sha(value):
    if type(value) is not str or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Invalid SHA-256')
    return value


def _identity(job, manifest_sha, parent_sha, step):
    if (type(step) is not int or step not in _plan()['schedules'][job['stage']]['saves']
            or (parent_sha is None) != (job['parent'] is None)):
        raise ValueError('Invalid parent or checkpoint boundary')
    if parent_sha is not None:
        _sha(parent_sha)
    return dict(job=job, manifest_sha=_sha(manifest_sha), parent_sha=parent_sha, step=step)


def _clock(t, step):
    updates, last = step - t['start'], step
    if t['stage'] == 'refit':
        # Every signed check ends a full block. LR belongs to the last *routed*
        # update, not necessarily the check tick (and never the compressed clock).
        if step % 4 or t['start'] % 4:
            raise ValueError('Unbalanced refit check')
        routes = list(ROUTES)
        random.Random(f"{t['routes']}:routes:{step//4-1}").shuffle(routes)
        index = 0 if t['role'] == 'encoder' else 1
        last -= next(i for i, route in enumerate(reversed(routes)) if route[index] == t['language'])
        updates //= 2
    if step == t['end'] and updates != t['updates']:
        raise ValueError('Wrong terminal exposure')
    return dict(step=step, updates=updates, presentations=updates*t['size'], last_update=last,
                lr=e14e_plan.rate(t, t['schedule'], last), deck=t['deck'], routes=t['routes'])


def _validation_counts(cells):
    """Rebuild the 14C validation summaries from the four 128-bit masks."""
    directions = {'-'.join(route) for route in ROUTES}
    if type(cells) is not dict or cells.keys() != set(e14_metrics.GROUPS):
        raise ValueError('Wrong validation groups')
    totals = dict(paired=0, all_four=0)
    for group, routes in cells.items():
        if type(routes) is not dict or routes.keys() != directions:
            raise ValueError('Wrong validation routes')
        for cell in routes.values():
            if type(cell) is not dict or not {'bits', 'form', 'exhausted'} <= cell.keys():
                raise ValueError('Malformed validation cell')
            bits = cell['bits']
            if (type(bits) is not dict or bits.keys() != set(e14_metrics.QUESTIONS) | totals.keys()
                    or not all(type(s) is str and re.fullmatch('[0-9a-f]{32}', s) for s in bits.values())):
                raise ValueError('Invalid validation masks')
            a, b, r, i = (int(bits[q], 16) for q in e14_metrics.QUESTIONS)
            if (bits['paired'] != f'{a & b:032x}' or bits['all_four'] != f'{a & b & r & i:032x}'
                    or any(type(cell[k]) is not int or cell[k] < 0 for k in ('form', 'exhausted'))
                    or cell['form'] + cell['exhausted'] > 512
                    or cell['exhausted'] + sum(n.bit_count() for n in (a, b, r, i)) > 512):
                raise ValueError('Inconsistent validation masks')
            counts = {k: int(s, 16).bit_count() for k, s in bits.items()}
            counts.update(a_relevant=(a & r).bit_count(), a_irrelevant=(a & i).bit_count(),
                          form=cell['form'], exhausted=cell['exhausted'], bits=bits)
            if not state._same(cell, counts):
                raise ValueError('Inconsistent validation counts')
            if group in ('early', 'late'):
                for k in totals:
                    totals[k] += counts[k]
    return totals


def validate_history(job, history, step):
    """Offline check of a complete validation prefix through the specified tick."""
    t = _trial(job)
    checks = _plan()['schedules'][t['stage']]['checks']
    if type(step) is not int or step not in checks or type(history) is not list:
        raise ValueError('Invalid history boundary')
    expected = [s for s in checks if s <= step]
    if len(history) != len(expected):
        raise ValueError('History gap')
    for row, tick in zip(history, expected, strict=True):
        if type(row) is not dict:
            raise ValueError('Malformed history row')
        fields = _clock(t, tick)
        for k in ('loss', 'train_loss', 'train_seconds', 'validation_seconds'):
            v = row.get(k)
            if type(v) is not float or not math.isfinite(v) or v < 0:
                raise ValueError('Invalid history metric')
            fields[k] = v
        peak = row.get('train_peak_bytes')
        if type(peak) is not int or peak < 0:
            raise ValueError('Invalid resource count')
        fields.update(train_peak_bytes=peak, paired=None, all_four=None, cells={})
        if t['stage'] == 'S':
            fields.update(cells=row.get('cells'), **_validation_counts(row.get('cells')))
        elif t['stage'] == 'refit':
            fields['anchor_sha'] = _sha(history[0].get('anchor_sha'))
        if not state._same(row, fields):
            raise ValueError('History schema, exposure, LR or validation mismatch')


def _stream(t, pools):
    if t['stage'] == 'refit':
        return e14_refit._Replay(pools, t, dict(sampler_seed=t['routes']))
    return Stream(pools, t['deck'], t['size'])


def _verify_stream(t, saved):
    # Replay only deck indices. No examples, vocabulary or data files needed.
    empty = {lang: {g: [()] * n for g, n in e14_data.TRAIN.items()} for lang in ('en', 'es')}
    replay = _stream(t, empty)
    while replay.step < saved['identity']['step']:
        replay.next()
    if not state._same(saved['stream'], replay.state_dict()):
        raise ValueError('Checkpoint stream drift')


def _fresh(t, device):
    if t['stage'] == 'refit':
        model, _ = e14_refit._fresh(t, device)
    else:
        model = e14_mod.build(t['stage'], t['seed'], device, batch_size=t['size'])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t['recipe'][0],
                            weight_decay=t['recipe'][2], foreach=False)
    return model, opt


def _optimizer(t, model, opt, row, saved):
    """Check AdamW's positional mapping and per-parameter (not global) clocks."""
    expected = opt.state_dict()['param_groups']
    expected[0]['lr'] = row['lr']
    if set(saved) != {'param_groups', 'state'} or not state._same(saved['param_groups'], expected):
        raise ValueError('AdamW configuration drift')
    names = state._layout(model, opt)['groups'][0]
    params = opt.param_groups[0]['params']
    # The fixed-depth, empty-memory prefix has no query, write or halt objective.
    active = {i for i, name in enumerate(names)
              if not name.startswith(('core.query_head.', 'core.write_head.', 'core.halt_head.'))}
    moments = saved['state']
    if moments.keys() != active or any(type(k) is not int for k in moments):
        raise ValueError('AdamW parameter inventory drift')
    steps = row['updates'] // 2 if t['stage'] == 'S' else row['updates']
    for i, entry in moments.items():
        if (entry.keys() != {'step', 'exp_avg', 'exp_avg_sq'}
                or not state._same(torch.tensor(float(steps)), entry['step'])
                or any(entry[k].shape != params[i].shape or entry[k].dtype != params[i].dtype
                       for k in ('exp_avg', 'exp_avg_sq'))):
            raise ValueError('AdamW clock or moment layout mismatch')


def _read(job, manifest_sha, root, device, parent_sha, step, sha, *, dependency=False):
    t = _trial(job)
    path = root / (_sha(sha) + '.pt')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError('Checkpoint SHA-256 mismatch')
        f.seek(0)
        saved = torch.load(f, weights_only=True, map_location='cpu')
    if saved.keys() != {'identity', 'layout', 'weights', 'optimizer', 'stream', 'history', 'rng', 'fingerprint'}:
        raise ValueError('Invalid checkpoint fields')
    # A refit receives its exact S file SHA. That file, not the refit request,
    # carries the prefix SHA; the terminal inventory separately joins this edge.
    if dependency and t['stage'] == 'S':
        parent_sha = saved['identity']['parent_sha']
    identity = _identity(job, manifest_sha, parent_sha, step)
    if not state._same(saved['identity'], identity):
        raise ValueError('Checkpoint identity mismatch')
    state._finite(saved)
    history = saved['history']
    validate_history(job, history, step)
    _verify_stream(t, saved)
    model, opt = _fresh(t, device)
    if not state._same(saved['layout'], state._layout(model, opt)):
        raise ValueError('Model or optimizer layout mismatch')
    state._weights(model, saved['weights'])
    _optimizer(t, model, opt, history[-1], saved['optimizer'])
    opt.load_state_dict(saved['optimizer'])
    if (not state._same(opt.state_dict(), saved['optimizer'])
            or fingerprint(model, opt) != saved['fingerprint']):
        raise ValueError('Restored state or fingerprint mismatch')
    # All draws use isolated generators (including initialization); dropout is zero.
    rng = saved['rng']
    if (rng.keys() != {'cpu', 'python', 'cuda'}
            or not state._same(rng['python'], random.Random(t['seed']).getstate())
            or not state._same(rng['cpu'], torch.Generator().manual_seed(t['seed']).get_state())
            or type(rng['cuda']) is not list or len(rng['cuda']) > 1
            or any(bool(row['train_peak_bytes']) != bool(rng['cuda']) for row in history)
            or any(r.dtype != torch.uint8 or r.ndim != 1 or not r.numel() for r in rng['cuda'])):
        raise ValueError('Checkpoint RNG mismatch')
    if torch.device(device).type == 'cuda':
        expected = torch.Generator(device=device).manual_seed(t['seed']).get_state()
        if not state._same(rng['cuda'], [expected]):
            raise ValueError('Checkpoint CUDA RNG mismatch')
    return model, opt, saved


def load(job, manifest_sha, root, device, parent_sha, step, sha):
    """Verify one content-addressed boundary without loading pools or ancestors."""
    model, _, saved = _read(job, manifest_sha, root, device, parent_sha, step, sha)
    return model.eval().requires_grad_(False), saved['history']


def _save(root, identity, model, opt, stream, history):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp = Path(folder) / 'checkpoint.pt'
        sha = state.save(tmp, model=model, opt=opt, stream=stream, history=history, identity=identity)
        path = root / (sha + '.pt')
        os.link(tmp, path)
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path, sha


def _update(t, model, opt, stream, anchor):
    if t['stage'] != 'refit':
        return e14_worker.update(model, opt, stream, t)
    if t['role'] == 'encoder':
        return e14e_sweep.update(dict(t, arm='stable'), t, model, opt, stream, anchor)
    batch = stream.next()
    if batch is None:
        return None
    opt.param_groups[0]['lr'] = e14e_plan.rate(t, 'baseline', stream.step)
    opt.zero_grad(set_to_none=True)
    loss = e14_refit._loss(model, anchor, t, batch)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite decoder loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item()


@torch.no_grad()
def _evaluate(t, model, anchor, pools):
    validation = pools['validation']
    if t['stage'] != 'refit':
        return e14_metrics.evaluate(model, validation)
    batch = [row for i in range(t['size']//8) for g in e14_metrics.GROUPS for row in validation[g][i][:2]]
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        loss = e14_refit._loss(model, anchor, t, batch)
        return dict(loss=loss.item(), paired=None, all_four=None, cells={}, anchor_sha=weight_hash(anchor))
    finally:
        for m, mode in modes:
            m.training = mode


def _initialize(job, manifest_sha, pools, root, device, parent_sha, resume):
    t = _trial(job)
    _identity(job, manifest_sha, parent_sha, job['end'])
    if (set(pools) != {'en', 'es', 'validation'}
            or any({g: len(rows) for g, rows in pools[lang].items()} != e14_data.TRAIN
                   for lang in ('en', 'es'))):
        raise ValueError('Expected only the verified training and validation pools')
    stream = _stream(t, pools)
    anchor = core = None
    if parent_sha is not None:
        parent = next(p for p in _plan()['jobs'] if p['key'] == job['parent'])
        source, _, saved = _read(parent, manifest_sha, root, device, None, parent['end'],
                                 parent_sha, dependency=True)
        anchor = source.anchor.eval().requires_grad_(False)
        if t['stage'] == 'S':
            core = source.core
            state._resume_stream(stream, saved)
        del source, _, saved
    random.seed(t['seed'])
    torch.manual_seed(t['seed'])
    history = []
    if resume is None:
        model, opt = _fresh(t, device)
        if core is not None:
            state._weights(model.core, core.state_dict())
            state._weights(model.anchor, anchor.state_dict())
    else:
        step, sha = resume
        if step == job['end']:
            raise ValueError('Cannot resume a completed job')
        model, opt, saved = _read(job, manifest_sha, root, device, parent_sha, step, sha)
        history = saved['history']
        state._resume_stream(stream, saved)
        # A restart must reproduce the exact seeded RNG, including device layout.
        if not state._same(state._rng(model), saved['rng']):
            raise ValueError('Resume RNG or device drift')
    if core is not None:
        if (weight_hash(core), weight_hash(anchor)) != (weight_hash(model.core), weight_hash(model.anchor)):
            raise ValueError('Changed prefix partners')
        anchor = model.anchor
    elif anchor is not None and history and history[-1]['anchor_sha'] != weight_hash(anchor):
        raise ValueError('Changed refit Anchor')
    return t, model, opt, stream, history, anchor


def run(job, manifest_sha, pools, root, device, parent_sha, resume, publish, stop):
    """Run one exact job. A raising stop or publication callback aborts immediately."""
    from scripts.e14f_identity import certificate, modules

    stop()
    if torch.get_default_dtype() != torch.float32 or torch.is_autocast_enabled(torch.device(device).type):
        raise ValueError('Expected FP32 without autocast')
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    with sdpa_kernel(SDPBackend.MATH):
        t, model, opt, stream, history, anchor = _initialize(
            job, manifest_sha, pools, root, device, parent_sha, resume)
        schedule = _plan()['schedules'][t['stage']]
        frozen = [anchor] if anchor is not None else []
        if t['stage'] == 'S':
            frozen.append(model.core)
        before = list(map(weight_hash, frozen))
        cuda = torch.device(device).type == 'cuda'
        updates = history[-1]['updates'] if history else 0
        for tick in schedule['checks']:
            if tick <= stream.step:
                continue
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            total, previous = 0., updates
            while stream.step < tick:
                stop()
                value = _update(t, model, opt, stream, anchor)
                if value is not None:
                    total += value
                    updates += 1
                    last = stream.step
            stop()
            if cuda:
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(device) if cuda else 0
            row = _clock(t, tick)
            if (updates, last, opt.param_groups[0]['lr']) != (row['updates'], row['last_update'], row['lr']):
                raise ValueError('Update clock drift')
            metrics = _evaluate(t, model, anchor, pools)
            if cuda:
                torch.cuda.synchronize(device)
            row.update(train_loss=total/(updates-previous), train_peak_bytes=peak, train_seconds=now-start,
                       validation_seconds=time.perf_counter()-now, **metrics)
            history.append(row)
            validate_history(job, history, tick)
            if list(map(weight_hash, frozen)) != before:
                raise ValueError('Frozen partner drift')
            if tick in schedule['saves']:
                stop()
                identity = _identity(job, manifest_sha, parent_sha, tick)
                _optimizer(t, model, opt, row, opt.state_dict())
                path, sha = _save(root, identity, model, opt, stream, history)
                hashes = modules(job, model)
                cert = None
                if tick == t['end'] and t.get('role') == 'encoder':
                    stop()
                    cert = certificate(job, manifest_sha, sha, parent_sha, model.eval(), anchor, pools)
                stop()
                publish(path, sha, identity, deepcopy(history), hashes, cert)
