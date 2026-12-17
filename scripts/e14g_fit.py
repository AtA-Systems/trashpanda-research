"""14G G2 offline fit. The caller owns provenance, the time guard, publication and V."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts import d13_data, e14_state as state, e14e_sweep, e14g_design as design, role_core
from scripts.e14_stream import Stream
from scripts.e14f_identity import gate, require, sha as check_sha
from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.language import TextEncoder, Tokenizer
from trashpanda.cognition.training import pad_fields, weight_hash

CHECKS = (0, 64, 256, 512, 1024)


@contextmanager
def _math(device):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('highest')
        with torch.autocast(torch.device(device).type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)


def _validate(job, source, slot):
    plan = design.plan()
    require(any(state._same(job, j) for j in plan['jobs']), 'Unknown fit job')
    lang = next(r['language'] for r in plan['sources'] if r['key'] == job['input'])
    require(type(slot) is int and slot == next(c[3] for c in design.CASES if c[0] == job['case']),
            'Unexpected slot')
    require(type(source) is TextEncoder and source.queries.shape == (32, 256)
            and source.block.linear1.weight.shape == (1024, 256)
            and source.pool.num_heads == source.block.self_attn.num_heads == 4
            and source.tokenizer.identity == d13_data.tokenizer(lang).identity, 'Wrong encoder')
    for m in source.modules():
        require(not m.training, 'Expected eval encoder')
        if isinstance(m, (nn.Dropout, nn.MultiheadAttention)):
            require((m.p if isinstance(m, nn.Dropout) else m.dropout) == 0, 'Unexpected dropout')
    _frozen(source, source.queries.device)
    return lang


def _frozen(module, device):
    require(all(not p.requires_grad and p.dtype == torch.float32 and p.device == device
                for p in module.parameters()), 'Expected frozen FP32 partner')
    state._finite(module.state_dict())


def _rate(job, step):
    peak = job['peak']
    return peak*step/64 if step <= 64 else peak*(1+math.cos(math.pi*(step-64)/960))/2


class _Deck:
    """Rebuild from step zero on restore; no pickle of a live pool or RNG."""
    def __init__(self, pools, job, lang):
        self.stream = Stream(pools, job['deck'], 64)
        self.lang = lang
        self.digest = hashlib.sha256()

    def draw(self):
        indices = [self.stream._draw((self.lang, g)) for g in design.TASKS]
        require(all(len(set(ids)) == len(ids) == 8 for ids in indices), 'Invalid draw')
        line = json.dumps([self.lang, indices], separators=(',', ':')) + '\n'
        self.digest.update(line.encode())
        self.stream.step += 1
        return indices

    def batch(self):
        pools = self.stream.pools[self.lang]
        pairs = [pools[g][i] for g, ids in zip(design.TASKS, self.draw()) for i in ids]
        require(all(len(pair) == 2 for pair in pairs), 'Expected A/B pairs')
        return [row for pair in pairs for row in pair]


def _tokens(role, lang, rows):
    tok = role.tokenizer.batch([tasks.render(x, lang, 0) for x in rows])
    require(len(rows) == 64 and tok.size(1) <= 32 and not (tok == Tokenizer.UNK).any(), 'Bad batch')
    return F.pad(tok, (0, 32-tok.size(1))).to(role.queries.device)


def _compare(a, b, skip=None):
    for x, y, shape in zip((a[0].values, a[1]), (b[0].values, b[1]), ((64, 32, 256), (64, 32))):
        require(x.shape == y.shape == shape and x.dtype == y.dtype == torch.float32
                and torch.isfinite(x).all() and torch.isfinite(y).all(), 'Invalid encoder output')
        if skip is None:
            require(torch.equal(x, y), 'Query override mismatch')
        else:
            require(torch.equal(x[:, :skip], y[:, :skip]) and torch.equal(x[:, skip+1:], y[:, skip+1:]),
                    'Non-target output drift')


class _Fit:
    def __init__(self, job, source, slot, restored=None):
        self.job, self.slot = job, slot
        self.role = deepcopy(source)
        self.row = None
        if job['arm'] == 'continue-all':
            if restored is not None:
                state._weights(self.role, restored)
            self.role.requires_grad_(True).train()
            self.params = dict(self.role.named_parameters())
        else:
            # Keep the frozen block in eval for BOTH training and scoring. Switching
            # it to train can change the transformer fastpath even with zero dropout.
            initial = source.queries[slot].detach().clone()
            if restored is not None:
                require(restored.shape == (256,) and restored.dtype == torch.float32, 'Bad row')
                initial.copy_(restored)
            elif job['arm'] == 'reset-row':
                rng = torch.Generator().manual_seed(job['reset_seed'])
                initial.copy_(torch.randn(256, generator=rng, device='cpu', dtype=torch.float32)*.02)
            self.row = nn.Parameter(initial)
            self.params = {'row': self.row}
        self.opt = torch.optim.AdamW(self.params.values(), lr=job['peak'], betas=(.9, .999),
                                     eps=1e-8, weight_decay=.01, foreach=False)

    def forward(self, tokens):
        q, i = self.role.queries, self.slot
        queries = torch.cat((q[:i], self.row[None], q[i+1:]))
        return torch.func.functional_call(self.role, {'queries': queries}, (tokens,))

    def weights(self):
        return self.role.state_dict() if self.row is None else self.row.detach()

    @torch.no_grad()
    def materialize(self):
        model = deepcopy(self.role).eval().requires_grad_(False)
        if self.row is not None:
            model.queries[self.slot].copy_(self.row)
        return model

    def update(self, anchor, lang, rows, n):
        self.opt.param_groups[0]['lr'] = _rate(self.job, n)
        self.opt.zero_grad(set_to_none=True)
        if self.row is None:
            loss = e14e_sweep.forward(self.role, anchor, dict(language=lang, arm='baseline'), rows, True)[0]
        else:
            target = anchor.inputs(pad_fields([tasks.structured_rows(x, 32) for x in rows], 32))
            pred, logits = self.forward(_tokens(self.role, lang, rows))
            i = self.slot
            valid = target.valid[:, i]
            mse = (pred.values[:, i]-target.values[:, i]).square().mean(-1)
            loss = (mse.masked_fill(~valid, 0).sum()/valid.sum()
                    + F.binary_cross_entropy_with_logits(logits[:, i], valid.float()))
        require(torch.isfinite(loss), 'Nonfinite loss')
        loss.backward()
        nn.utils.clip_grad_norm_(self.params.values(), 1., error_if_nonfinite=True, foreach=False)
        self.opt.step()

    def screen(self, source, anchor, lang, pools):
        model = self.materialize()
        if self.row is not None:
            require(weight_hash(self.role) == weight_hash(source), 'Frozen state drift')
            for group in design.TASKS:
                rows = [x for q in pools['validation'][group] for x in q[:2]]
                tokens = _tokens(source, lang, rows)
                # Compare the actual grad-enabled intervention to normal no-grad inference.
                actual = self.forward(tokens)
                with torch.no_grad():
                    out = model(tokens)
                    _compare(actual, out)
                    _compare(source(tokens), out, self.slot)
        local = e14e_sweep.local(model, anchor, {'language': lang}, pools)
        gate(local)
        return model, local

    def restore_optimizer(self, saved, n):
        expected = self.opt.state_dict()['param_groups']
        expected[0]['lr'] = _rate(self.job, n)
        require(state._same(saved['param_groups'], expected) and set(saved['state']) == set(range(len(self.params))),
                'Optimizer layout mismatch')
        for k, p in enumerate(self.params.values()):
            entry = saved['state'][k]
            require(set(entry) == {'step', 'exp_avg', 'exp_avg_sq'}
                    and state._same(entry['step'], torch.tensor(float(n), dtype=torch.float32))
                    and all(entry[name].shape == p.shape and entry[name].dtype == p.dtype
                            for name in ('exp_avg', 'exp_avg_sq')), 'AdamW clock or shape mismatch')
        self.opt.load_state_dict(saved)
        require(state._same(self.opt.state_dict(), saved), 'Optimizer restore mismatch')


def _read(job, identity, source, slot, path, sha, checks):
    lang = _validate(job, source, slot)
    with open(path, 'rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == check_sha(sha), 'Checkpoint SHA mismatch')
        f.seek(0)
        saved = torch.load(f, weights_only=True, map_location='cpu')
    state._finite(saved)
    meta = saved['metadata']
    n = meta['step']
    require(set(saved) == {'job', 'slot', 'metadata', 'weights', 'names', 'optimizer', 'stream'}
            and set(meta) == {'identity', 'step', 'history', 'batch_sha', 'component_sha', 'source_sha', 'anchor_sha'}
            and state._same(saved['job'], job) and state._same(saved['slot'], slot)
            and state._same(meta['identity'], identity) and meta['source_sha'] == weight_hash(source)
            and type(n) is int and n in checks[-2:], 'Checkpoint identity mismatch')
    check_sha(meta['anchor_sha'])
    # Audit can replay index-only decks from lengths, without access to any pool.
    lengths = saved['stream']['lengths']
    sizes = {s: {g: range(lengths[s, g]) for g in design.TASKS} for s in ('en', 'es')}
    deck = _Deck(sizes, job, lang)
    for _ in range(n):
        deck.draw()
    require(state._same(deck.stream.state_dict(), saved['stream']) and meta['batch_sha'] == deck.digest.hexdigest(),
            'Checkpoint batch replay mismatch')
    require(state._same([h['step'] for h in meta['history']], [s for s in checks if s <= n]), 'Bad history')
    for h in meta['history']:
        gate(h['local'])
    fit = _Fit(job, source, slot, saved['weights'])
    require(saved['names'] == list(fit.params), 'Parameter order mismatch')
    fit.restore_optimizer(saved['optimizer'], n)
    model = fit.materialize()
    require(weight_hash(model) == meta['component_sha'], 'Component mismatch')
    return fit, model, meta, saved['stream']


def load(job, identity, source, slot, path, sha):
    """Read either verified boundary, without exposing any training or audit examples."""
    _, model, meta, _ = _read(job, identity, source, slot, path, sha, CHECKS)
    return model, meta


def run(job, identity, source, anchor, lang, slot, pools, root, publish, stop, resume=None):
    """Publish verified boundaries; return terminal metadata. A truthy stop aborts."""
    return _run(job, identity, source, anchor, lang, slot, pools, root, publish, stop, resume, CHECKS)


def _run(job, identity, source, anchor, lang, slot, pools, root, publish, stop, resume, checks):
    require(lang == _validate(job, source, slot), 'Wrong language')
    device = source.queries.device
    _frozen(anchor, device)
    require(anchor.arm == 'separate' and not anchor.training, 'Wrong Anchor')
    require(set(pools) == {'en', 'es', 'validation'} and set(pools['validation']) == set(design.TASKS)
            and all(len(qs) == 32 and all(len(q) == 4 for q in qs) for qs in pools['validation'].values()),
            'Expected S only')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    partners = dict(source_sha=weight_hash(source), anchor_sha=weight_hash(anchor))
    deck = _Deck(pools, job, lang)
    with _math(device), torch.enable_grad():
        if resume is None:
            fit = _Fit(job, source, slot)
            history = []
            start = 0
        else:
            fit, _, meta, stream = _read(job, identity, source, slot, *resume, checks)
            require(meta['step'] == checks[-2] and meta['anchor_sha'] == partners['anchor_sha'], 'Bad resume')
            for _ in range(meta['step']):
                deck.draw()
            require(state._same(stream, deck.stream.state_dict()) and meta['batch_sha'] == deck.digest.hexdigest(),
                    'Deck replay mismatch')
            history = meta['history']
            require(state._same(fit.screen(source, anchor, lang, pools)[1], history[-1]['local']), 'S replay mismatch')
            start = meta['step']+1
        for n in range(start, checks[-1]+1):
            if n:
                if stop():
                    raise InterruptedError('Fit time guard')
                fit.update(anchor, lang, deck.batch(), n)
            if n not in checks:
                continue
            model, local = fit.screen(source, anchor, lang, pools)
            history.append(dict(step=n, local=local))
            if n not in checks[-2:]:
                continue
            require(weight_hash(source) == partners['source_sha'] and weight_hash(anchor) == partners['anchor_sha'],
                    'Partner drift')
            meta = dict(identity=identity, step=n, history=deepcopy(history), batch_sha=deck.digest.hexdigest(),
                        component_sha=weight_hash(model), **partners)
            payload = dict(job=job, slot=slot, metadata=meta, weights=fit.weights(), names=list(fit.params),
                           optimizer=fit.opt.state_dict(), stream=deck.stream.state_dict())
            with TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp)/'fit.pt'
                torch.save(payload, path)
                with path.open('rb') as f:
                    sha = hashlib.file_digest(f, 'sha256').hexdigest()
                restored, _, verified, stream = _read(job, identity, source, slot, path, sha, checks)
                require(state._same(verified, meta) and state._same(stream, payload['stream'])
                        and state._same(restored.opt.state_dict(), payload['optimizer']), 'Save verification failed')
                final = root/(sha+'.pt')
                path.replace(final)
            publish(final, sha, deepcopy(meta))
        return meta


def _synthetic(device, lang):
    # Hand-built grammar fixtures, never an experiment generator or a saved pool.
    def example(task, i):
        a = f'e{i%8}'
        if task == 'variables':
            return dict(family='variables', target=a, instructions=[['set', a, 'v0'],
                        ['set', 'e1', 'v1'], ['set', 'e2', 'v2']])
        length = 2 if task == 'one' else 6
        return dict(family='graph', start=a, labels=['l0'] if length == 2 else ['l0', 'l1'],
                    edges=[[a if j == 0 else f'e{j}', f'l{j}', f'e{j+1}'] for j in range(length)])

    pools = {s: {g: [[example(g, 2*i+j) for j in range(width)] for i in range(count)]
                 for g in design.TASKS} for s, count, width in [('en', 11, 2), ('es', 11, 2), ('validation', 32, 4)]}
    cfg = resolve('latent-core-research', dict(seed=7, device='cpu', batch=64))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        source = TextEncoder(cfg, d13_data.tokenizer(lang))
        anchor = role_core.BankedAnchor(cfg, 'separate')
    return source.to(device).eval().requires_grad_(False), anchor.to(device).eval().requires_grad_(False), pools


def preflight(device, root):
    """Live-device synthetic two-update fork. Delete all scratch files on exit."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    report = dict(device=str(device), dtype='float32', batch=64, slots=32, width=256, arms={})
    with TemporaryDirectory(dir=root) as tmp, _math(device), torch.enable_grad():
        for index, lang, slot in [(0, 'es', 1), (13, 'en', 17), (2, 'es', 1)]:
            job = design.plan()['jobs'][index]
            source, anchor, pools = _synthetic(device, lang)
            baseline = weight_hash(source)
            args = (job, {'synthetic': True}, source, anchor, lang, slot, pools, Path(tmp))
            checks = (0, 1, 2)
            boundaries = []
            expected = _run(*args, lambda p, h, m: boundaries.append((p, h)), lambda: False, None, checks)
            # Keep an independent snapshot: a content-addressed replay may write the same file.
            reference, model, _, _ = _read(job, args[1], source, slot, *boundaries[-1], checks)
            require(expected['component_sha'] != baseline, 'Synthetic fit had no effect')
            rows = [x for q in pools['validation']['late'] for x in q[:2]]
            tokens = _tokens(source, lang, rows)
            with torch.no_grad():
                before, after = source(tokens), model(tokens)
                require(not torch.equal(before[0].values[:, slot], after[0].values[:, slot]), 'No row effect')
                if reference.row is not None:
                    model.queries[slot].copy_(source.queries[slot])
                else:
                    state._weights(model, source.state_dict())
                _compare(before, model(tokens))
                require(weight_hash(model) == baseline, 'Rollback failed')

            class Interrupted(Exception):
                pass

            def interrupt(path, sha, meta):
                require(meta['step'] == 1, 'Missed synthetic save')
                raise Interrupted(path, sha)

            try:
                _run(*args, interrupt, lambda: False, None, checks)
            except Interrupted as exc:
                resume = exc.args
            else:
                raise ValueError('Failed to interrupt')
            actual = _run(*args, lambda p, h, m: boundaries.append((p, h)), lambda: False, resume, checks)
            replay, _, _, stream = _read(job, args[1], source, slot, *boundaries[-1], checks)
            require(state._same(actual, expected) and state._same(reference.weights(), replay.weights())
                    and state._same(reference.opt.state_dict(), replay.opt.state_dict())
                    and stream['step'] == 2 and weight_hash(source) == baseline, 'Nondeterministic resume')
            report['arms'][job['arm']] = dict(slot=slot, component_sha=actual['component_sha'],
                                             batch_sha=actual['batch_sha'], resume=True, rollback=True)
    return report
