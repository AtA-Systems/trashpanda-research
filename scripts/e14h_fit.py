"""14H encoder continuations. Caller owns origin provenance, publication and V."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import torch

from scripts import (d13_data, e14_lock, e14_refit, e14_state as state, e14e_sweep,
                     e14f_fit, e14g_fit, e14h_design as design)
from scripts.e14_profile import ROUTES
from scripts.e14_stream import Stream
from scripts.e14f_identity import gate, require
from trashpanda.cognition import tasks
from trashpanda.cognition.training import weight_hash

GROUPS = d13_data.GROUPS
HORIZON = 19228


def stream_sha(saved):
    obj = saved.copy()
    for key in ('lengths', 'remaining', 'epochs'):
        obj[key] = {':'.join(k): v for k, v in saved[key].items()}
    return e14_lock.digest(obj)


class _Deck:
    """Index-only control, including the skipped ticks of the original route clock."""
    def __init__(self, job, pools, start):
        self.job = job
        sizes = {s: {g: range(len(pools[s][g])) for g in GROUPS} for s in ('en', 'es')}
        self.control = Stream(sizes, job['deck'], 64)
        self.control.step = start
        self.digest = hashlib.sha256()

    def tick(self, stream=None):
        t, lang = self.control, self.job['language']
        block, offset = divmod(t.step, 4)
        routes = list(ROUTES)
        random.Random(f"{self.job['routes']}:routes:{block}").shuffle(routes)
        t.step += 1
        batch = stream.next() if stream is not None else None
        if routes[offset][0] != lang:
            require(batch is None, 'Skipped route yielded examples')
            return None
        ids = [t._draw((lang, g)) for g in GROUPS]
        if t.step > HORIZON:
            line = json.dumps([lang, ids], separators=(',', ':')) + '\n'
            self.digest.update(line.encode())
        if stream is None:
            return ids
        expected = [x for g, indices in zip(GROUPS, ids) for i in indices for x in stream.pools[lang][g][i]]
        require(batch is not None and len(expected) == len(batch) == 64 and
                all(x is y for x, y in zip(batch, expected)), 'Ordered batch drift')
        return batch

    def draw(self, stream):
        while True:
            batch = self.tick(stream)
            if batch is not None:
                return batch

    def boundary(self, stream, tick, *, drain=False):
        # Only even physical save points have a fixed route boundary. Never
        # advance to an inferred tick at the odd hold-end observation.
        while self.control.step < tick:
            drawn = self.tick(stream if drain else None)
            require(not drain or drawn is None, 'Unexpected active route')
        require(self.control.step == tick and state._same(self.control.state_dict(), stream.state_dict()),
                'Sampler state mismatch')


def _adam(role):
    return torch.optim.AdamW(role.parameters(), lr=design.PEAK, weight_decay=.01, foreach=False)


def _check_opt(role, opt, steps, lr):
    require(type(opt) is torch.optim.AdamW and state._layout(role, opt)['groups'] ==
            [[k for k, _ in role.named_parameters()]], 'Wrong optimizer or parameter order')
    e14f_fit._optimizer({'stage': 'refit'}, role, _adam(role), dict(updates=steps, lr=lr), opt.state_dict())
    state._finite(opt.state_dict())


def _update(job, role, opt, anchor, batch, lr):
    opt.param_groups[0]['lr'] = lr
    opt.zero_grad(set_to_none=True)
    if job['input'].startswith('14D-'):
        trial = dict(language=job['language'], role='encoder', size=64)
        loss = e14_refit._loss(role, anchor, trial, batch)
    else:
        trial = dict(language=job['language'], arm='stable')
        loss = e14e_sweep.forward(role, anchor, trial, batch, True)[0]
    require(torch.isfinite(loss), 'Nonfinite local loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(role.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.item(), norm.item()


@torch.no_grad()
def _screen(job, role, anchor, pools):
    role.eval()
    local = e14e_sweep.local(role, anchor, job, pools)
    gate(local)
    groups = local['groups']
    peak = max(([g, i] for g in GROUPS for i in range(32) if groups[g]['valid'][i]),
               key=lambda pair: groups[pair[0]]['mse'][pair[1]])
    wrong, by_label = {}, {}
    i = job['diagnostic_slot']
    for g in GROUPS:
        rows = [x for world in pools['validation'][g] for x in world[:2]]
        _, mse, valid, logits = e14e_sweep.forward(role, anchor, job, rows)
        require(torch.isfinite(logits).all() and torch.isfinite(mse).all(), 'Nonfinite screen')
        wrong[g] = ((logits >= 0) != valid).sum(0).tolist()
        require(sum(wrong[g]) == groups[g]['wrong_validity'], 'Validity drift')
        if g in ('early', 'late'):
            labels = [x['edges'][i][1] if i < 16 else x['labels'][i-16] for x in rows]
            by_label[g] = {}
            for label in tasks.LABELS:
                ids = [j for j, value in enumerate(labels) if value == label]
                by_label[g][label] = dict(n=len(ids), mse=mse[ids, i].mean().item() if ids else None)
            require(sum(x['n'] for x in by_label[g].values()) == 64, 'Unknown label')
    role.train()
    return dict(local=local, peak=peak, wrong=wrong, by_label=by_label)


class _Fit:
    def __init__(self, job, identity, role, opt, stream, anchor, *, start=2500, checks=None):
        if checks is None:
            require(any(state._same(job, j) for j in design.plan()['jobs']), 'Unknown 14H job')
            checks = design.checks(job['arm'])
        self.job, self.identity, self.checks = job, identity, checks
        self.role, self.stream, self.anchor = role, stream, anchor
        device = next(role.parameters()).device
        require(device.type in ('cpu', 'cuda') and all(p.requires_grad and p.device == device and
                p.dtype == torch.float32 for p in role.parameters()), 'Expected trainable FP32 encoder')
        e14g_fit._frozen(anchor, device)
        require(not anchor.training and role.tokenizer.identity == d13_data.tokenizer(job['language']).identity,
                'Anchor or tokenizer drift')
        state._finite(role.state_dict())
        require(type(stream) is e14_refit._Replay and stream.route_seed == job['routes'] and
                stream.language == job['language'] and stream.index == 0, 'Wrong replay routing')
        self.deck = _Deck(job, stream.pools, start)
        self.deck.boundary(stream, job['origin'])
        self.base = (job['origin']-start)//2
        _check_opt(role, opt, self.base, opt.param_groups[0]['lr'])
        if job['initial_optimizer'] == 'fresh':
            opt, self.base = _adam(role), 0
        self.opt = opt
        self.source_sha, self.anchor_sha = weight_hash(role), weight_hash(anchor)
        self.rng = state._rng(role)
        self.history = []

    def binding(self, n):
        return dict(job=self.job, identity=self.identity, step=HORIZON+2*n)

    def metadata(self, n):
        require(weight_hash(self.anchor) == self.anchor_sha, 'Anchor changed')
        require(state._same(state._rng(self.role), self.rng), 'Unexpected RNG consumption')
        _check_opt(self.role, self.opt, self.base+n-self.checks[0], design.rate(self.job['arm'], n))
        return dict(identity=self.identity, step=n, history=deepcopy(self.history),
                    batch_sha=self.deck.digest.hexdigest(), component_sha=weight_hash(self.role),
                    anchor_sha=self.anchor_sha, source_sha=self.source_sha,
                    stream_sha=stream_sha(self.stream.state_dict()))

    def restore(self, path, sha, allowed):
        # Accept only a pinned, weights-only artifact. Discover the route clock
        # before handing the full externally supplied binding to 14A restore.
        with open(path, 'rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == sha, 'Checkpoint SHA mismatch')
            f.seek(0)
            tick = torch.load(f, weights_only=True, map_location='cpu')['identity']['step']
        n = (tick-HORIZON)//2
        require(type(tick) is int and tick == HORIZON+2*n and n in allowed, 'Unexpected restore boundary')
        (meta,) = state.restore(path, model=self.role, opt=self.opt, stream=self.stream,
                                identity=self.binding(n), sha256=sha)
        self.deck.boundary(self.stream, tick)
        self.history = meta['history']
        require(state._same([r['step'] for r in self.history], [i for i in self.checks if i <= n]),
                'Incomplete observation history')
        for row in self.history:
            gate(row['local'])
        require(state._same(meta, self.metadata(n)), 'Restored evidence mismatch')
        return meta

    def save(self, root, n, publish):
        binding = self.binding(n)
        self.deck.boundary(self.stream, binding['step'], drain=True)
        meta = self.metadata(n)
        path, sha = e14f_fit._save(Path(root), binding, self.role, self.opt, self.stream, [meta])
        disk = state._read(path, binding, sha)
        expected = dict(history=[meta], weights=self.role.state_dict(), optimizer=self.opt.state_dict(),
                        stream=self.stream.state_dict(), rng=self.rng, layout=state._layout(self.role, self.opt))
        require(all(state._same(disk[k], v) for k, v in expected.items()) and
                disk['fingerprint'] == e14_refit.fingerprint(self.role, self.opt), 'Save verification failed')
        publish(path, sha, deepcopy(meta))
        return meta

    def train(self, pools, root, publish, stop, resume):
        require(self.stream.pools is pools and set(pools) == {'en', 'es', 'validation'} and
                all(set(groups) == set(GROUPS) for groups in pools.values()) and
                all(len(rows) == 32 for rows in pools['validation'].values()), 'Expected training and S only')
        job, checks = self.job, self.checks
        first = last = checks[0]
        elapsed = 0.
        if resume is not None:
            meta = self.restore(*resume, [job['saves'][-2]])
            last = meta['step']
            first = last+1
            elapsed = self.history[-1]['elapsed']
            screen = _screen(job, self.role, self.anchor, pools)
            require(all(state._same(v, self.history[-1][k]) for k, v in screen.items()), 'Midpoint S drift')
        self.role.train()
        loss = norm = 0.
        lr = None
        start = time.monotonic()
        for n in range(first, checks[-1]+1):
            if n != checks[0]:
                if stop():
                    raise InterruptedError('14H time guard')
                lr = design.rate(job['arm'], n)
                value, grad = _update(job, self.role, self.opt, self.anchor, self.deck.draw(self.stream), lr)
                loss += value
                norm += grad
            if n not in checks:
                continue
            screen = _screen(job, self.role, self.anchor, pools)
            count = n-last
            self.history.append(dict(step=n, updates=n-checks[0], **screen, lr=lr,
                                     train_loss=loss/count if count else None,
                                     grad_norm=norm/count if count else None,
                                     elapsed=elapsed+(time.monotonic()-start)))
            last, loss, norm = n, 0., 0.
            if n in job['saves']:
                meta = self.save(root, n, publish)
        return meta


def run(job, identity, role, opt, stream, anchor, pools, root, publish, stop, resume=None):
    require(resume is None or job['arm'] == 'keep-hold', 'Only primary midpoint may resume')
    with e14g_fit._math(next(role.parameters()).device), torch.enable_grad():
        fit = _Fit(job, identity, role, opt, stream, anchor)
        return fit.train(pools, root, publish, stop, resume)


def load(job, identity, role, opt, stream, anchor, path, sha):
    with e14g_fit._math(next(role.parameters()).device):
        fit = _Fit(job, identity, role, opt, stream, anchor)
        meta = fit.restore(path, sha, job['saves'])
        role.zero_grad(set_to_none=True)
        return role.eval().requires_grad_(False), meta


def _fixture(job, device):
    # Use a short real replay clock and two actual updates for nonempty Adam state.
    start = HORIZON-4
    role, anchor, pools = e14g_fit._synthetic(device, job['language'])
    role.train().requires_grad_(True)
    opt = _adam(role)
    trial = dict(start=start, seed=job['seed'], size=64, language=job['language'], role='encoder')
    stream = e14_refit._Replay(pools, trial, dict(sampler_seed=job['routes']))
    while stream.step < HORIZON:
        batch = stream.next()
        if batch is not None:
            _update(job, role, opt, anchor, batch, design.PEAK)
    return _Fit(job, {'synthetic': True}, role, opt, stream, anchor, start=start, checks=[0, 2, 4])


def preflight(device, root):
    """Exercise both objectives, reset policies and cold restores on the requested device."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    report = dict(device=str(device), dtype='float32', batch=64, slots=32, width=256, arms={})
    jobs = design.plan()['jobs']
    with TemporaryDirectory(dir=root) as tmp, e14g_fit._math(device), torch.enable_grad():
        for job in (jobs[0], jobs[12]):
            job = dict(job, saves=[2, 4])
            folder = Path(tmp)/job['arm']
            baseline = _fixture(job, device)
            expected = baseline.train(baseline.stream.pools, folder/'full', lambda *_: None, lambda: False, None)

            def interrupt(path, sha, meta):
                require(meta['step'] == 2, 'Missed midpoint')
                raise InterruptedError(path, sha)

            first = _fixture(job, device)
            try:
                first.train(first.stream.pools, folder/'interrupted', interrupt, lambda: False, None)
            except InterruptedError as exc:
                resume = exc.args
            else:
                raise ValueError('Failed to interrupt')
            replay = _fixture(job, device)
            # Prove restoration actually rewinds RNGs even though the encoder has zero dropout.
            random.random()
            torch.rand(1)
            torch.rand(1, device=device)
            actual = replay.train(replay.stream.pools, folder/'restored', lambda *_: None, lambda: False, resume)
            for meta in (expected, actual):
                for row in meta['history']:
                    del row['elapsed']
            require(state._same(expected, actual) and expected['source_sha'] != actual['component_sha'] and
                    state._same(baseline.stream.state_dict(), replay.stream.state_dict()) and
                    state._same(baseline.opt.state_dict(), replay.opt.state_dict()) and
                    e14_refit.fingerprint(baseline.role, baseline.opt) == e14_refit.fingerprint(replay.role, replay.opt),
                    'Interrupted fit was not bitwise equivalent')
            report['arms'][job['arm']] = dict(component_sha=actual['component_sha'], batch_sha=actual['batch_sha'],
                                             resume=True, bitwise=True)
    return report
