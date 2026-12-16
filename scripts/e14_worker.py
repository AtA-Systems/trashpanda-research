"""14A calibration worker. Data and immutable identity in, acknowledged boundaries out."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import transformers

from scripts import e14_plan as plan, e14_state as state, e14_metrics
from scripts.e14_forecast import verify
from scripts.e14_profile import fingerprint, trace, STAGES, ROUTES
from scripts.e14_scale import api, training_rows
from scripts.e14_stream import Stream, load


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def emit(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), separators=(',', ':'), allow_nan=False), flush=True)


def publish(path, sha, identity, history, initial):
    emit('save', size=path.stat().st_size, sha=sha, identity=identity, history=history, initial=initial)
    with path.open('rb') as f:
        shutil.copyfileobj(f, sys.stdout.buffer)
    sys.stdout.buffer.flush()
    if sys.stdin.buffer.readline() != f'verified {sha}\n'.encode():
        raise RuntimeError('No matching publication receipt')


def fresh(t, pools, device):
    random.seed(t['seed'])
    torch.manual_seed(t['seed'])
    model = api(t['arm']).build(t['arm'], t['seed'], device, batch_size=t['size'])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t['recipe'][0],
                            weight_decay=t['recipe'][2], foreach=False)
    return model, opt, Stream(pools, 100000+t['seed'], t['size'])


def update(model, opt, stream, t):
    lr = plan.rate(t, stream.step+1)
    for group in opt.param_groups:
        group['lr'] = lr
    opt.zero_grad(set_to_none=True)
    loss = api(t['arm']).loss(model, t['arm'], *stream.next())
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite calibration loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item()


def costs(device):
    p1 = verify()
    results = {}
    for arm in STAGES:
        model = api(arm).build(arm, 14901, device, batch_size=64)
        results[arm] = {}
        for i, route in enumerate(ROUTES):
            model.zero_grad(set_to_none=True)
            rows = training_rows(i, 64, 0)
            count, ops = trace(lambda: api(arm).loss(model, arm, rows, *route).backward())
            key = '-'.join(route)
            if count != 4*p1['stages'][arm]['routes'][key]['flops']:
                raise ValueError('Changed per-row cost')
            results[arm][key] = dict(flops=count, ops=ops)
    return results


def run(request, pools, device, root):
    t, base = request['trial'], request['base']
    arm = t['arm']
    if t != plan.job(t['size'], t['seed'], t['config'], arm):
        raise ValueError('Trial drift')
    drill = t['seed'] == 14900
    model, opt, stream = fresh(t, pools, device)
    incoming = request.get('incoming')
    history = []
    initial = fingerprint(model, opt)
    if incoming:
        ident = incoming['identity']
        origin = plan.job(t['size'],t['seed'],0,'prefix') if incoming['fork'] else t
        if ident != dict(base=base, trial=origin, step=ident['step']):
            raise ValueError('Wrong run, experiment, deadline or parent')
        kwargs = dict(model=model, stream=stream, identity=ident, sha256=incoming['sha'])
        path = root / (incoming['sha'] + '.pt')
        if incoming['fork']:
            state.fork(path, **kwargs)
            initial = fingerprint(model, opt)
            if stream.step != t['start']:
                raise ValueError('Nonterminal parent')
        else:
            history = state.restore(path, opt=opt, **kwargs)
            initial = incoming['initial']
            expected = [s for s in plan.checks(t)[0] if s <= stream.step]
            if not drill and [h['step'] for h in history] != expected:
                raise ValueError('Validation history gap')
    if stream.step < t['start'] or stream.step >= t['end']:
        raise ValueError('Missing parent or completed trial')
    emit('ready', key=t['key'], step=stream.step, initial=initial)
    checks, saves = plan.checks(t)
    total_loss = 0.
    last = stream.step
    begin = time.perf_counter()
    while stream.step < t['end']:
        if time.time() >= base['deadline']-180:
            raise TimeoutError('Immutable deadline')
        total_loss += update(model,opt,stream,t)
        step = stream.step
        if drill:
            if step == 4:
                history = [dict(step=4, loss=total_loss/4)]
            elif step == 5:
                emit('done', key=t['key'], replay=fingerprint(model,opt), history=history)
                return
            else:
                continue
        elif step in checks:
            now = time.perf_counter()
            # Verify real validation parity once per quality arm and size before relying on it.
            parity = not history and t['seed'] == plan.QUALITY and arm != 'prefix'
            metrics = e14_metrics.evaluate(model, pools['validation'], parity=parity)
            history.append(dict(step=step, train_loss=total_loss/(step-last), train_seconds=now-begin,
                                validation_seconds=time.perf_counter()-now, parity=parity, **metrics))
            emit('validation', key=t['key'], step=step, loss=metrics['loss'],
                 paired=metrics['paired'], all_four=metrics['all_four'])
            last, total_loss = step, 0.
        else:
            continue
        if step in saves or drill:
            identity = dict(base=base, trial=t, step=step)
            path = root / f'{t["key"]}-{step}.pt'
            sha = state.save(path, model=model, opt=opt, stream=stream, history=history, identity=identity)
            publish(path, sha, identity, history, initial)
            if arm == 'prefix' and step == t['end']:
                path.replace(root / (sha+'.pt'))
            else:
                path.unlink()
        begin = time.perf_counter()
    emit('done', key=t['key'], initial=initial, terminal=fingerprint(model,opt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=json.loads)
    request = parser.parse_args().request
    base = request['base']
    if not (0 < base['deadline']-time.time() <= 86400 and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='Tesla T4'):
        raise ValueError('Wrong environment or deadline')
    env = [str(torch.__version__), torch.version.cuda, transformers.__version__, sys.version.split()[0]]
    if base['env'] != env:
        raise ValueError('Changed software environment')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with sdpa_kernel(SDPBackend.MATH):
        if request.get('profile'):
            emit('costs', results=costs('cuda'))
            return
        path = Path('pools.json.gz')
        if digest(path) != base['pools']:
            raise ValueError('Changed training/validation pools')
        root = Path('state')
        root.mkdir(exist_ok=True)
        run(request, load(path), 'cuda', root)


if __name__ == '__main__':
    main()
