"""Immutable 14A update boundaries and prefix-only initialization."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch

from scripts.e14_profile import fingerprint


def _identity(value):
    if not isinstance(value, dict) or type(value.get('step')) is not int or value['step'] < 0:
        raise ValueError('Invalid checkpoint identity or step')
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    if json.loads(text) != value:
        raise ValueError('Expected JSON identity')
    return text


def _finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite(item)
    elif torch.is_tensor(value):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint tensor')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite checkpoint value')


def _same(a, b):
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _layout(model, opt):
    # AdamW restores moments positionally, not by parameter name.
    names = {p: name for name, p in model.named_parameters()}
    return dict(arm=getattr(model, 'arm', None),
                trainable=[name for p, name in names.items() if p.requires_grad],
                groups=[[names[p] for p in group['params']] for group in opt.param_groups])


def _rng(model):
    cuda = torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else []
    return dict(python=random.getstate(), cpu=torch.get_rng_state(), cuda=cuda)


def _boundary(stream, identity):
    if not _same(stream.step, identity['step']):
        raise ValueError('Stream step does not match update boundary')


def _resume_stream(stream, state):
    stream.load_state_dict(state['stream'])
    _boundary(stream, state['identity'])
    if not _same(stream.state_dict(), state['stream']):
        raise ValueError('Checkpoint stream state mismatch')


def save(path, *, model, opt, stream, history, identity):
    """Publish once, returning the SHA-256 of the complete checkpoint file."""
    # Strip JSON-compatible subclasses (e.g. torch.__version__) for weights_only loads.
    identity = json.loads(_identity(identity))
    _boundary(stream, identity)
    if not isinstance(history, list):
        raise ValueError('Expected validation history list')
    state = dict(identity=identity, layout=_layout(model, opt), weights=model.state_dict(),
                 optimizer=opt.state_dict(), stream=stream.state_dict(), history=history,
                 rng=_rng(model), fingerprint=fingerprint(model, opt))
    _finite(state)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        torch.save(state, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.seek(0)
        digest = hashlib.file_digest(tmp, 'sha256').hexdigest()
        # Unlike replace(), link fails atomically if another writer published first.
        os.link(tmp.name, path)
    return digest


def _read(path, identity, sha256):
    with open(path, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha256:
            raise ValueError('Checkpoint SHA-256 mismatch')
        f.seek(0)
        state = torch.load(f, map_location='cpu', weights_only=True)
    if _identity(state['identity']) != _identity(identity):
        raise ValueError('Checkpoint identity mismatch')
    if not isinstance(state['history'], list):
        raise ValueError('Expected validation history list')
    _finite(state)
    return state


def _weights(model, weights):
    current = model.state_dict()
    if current.keys() != weights.keys() or any(
            t.dtype != weights[k].dtype or t.shape != weights[k].shape for k, t in current.items()):
        raise ValueError('Checkpoint weight layout mismatch')
    model.load_state_dict(weights, strict=True)


def restore(path, *, model, opt, stream, identity, sha256):
    """Resume on fresh objects; discard them if any verification fails."""
    state = _read(path, identity, sha256)
    rng = state['rng']
    if state['layout'] != _layout(model, opt) or len(rng['cuda']) != len(_rng(model)['cuda']):
        raise ValueError('Checkpoint model, optimizer or device layout mismatch')
    _weights(model, state['weights'])
    opt.load_state_dict(state['optimizer'])
    _resume_stream(stream, state)
    if (fingerprint(model, opt) != state['fingerprint']
            or not _same(opt.state_dict(), state['optimizer'])):
        raise ValueError('Checkpoint fingerprint or restored state mismatch')
    random.setstate(rng['python'])
    torch.set_rng_state(rng['cpu'])
    if rng['cuda']:
        torch.cuda.set_rng_state_all(rng['cuda'])
    if not _same(_rng(model), rng):
        raise ValueError('Checkpoint RNG mismatch')
    return state['history']


def fork(path, *, model, identity, sha256, stream=None):
    """Import only shared modules and, if supplied, continue the prefix sampler."""
    state = _read(path, identity, sha256)
    if state['layout']['arm'] != 'prefix' or model.arm not in ('S', 'J'):
        raise ValueError('Expected prefix to S/J fork')
    shared = torch.nn.ModuleDict({'core': model.core, 'anchor': model.anchor})
    weights = {k: v for k, v in state['weights'].items() if k.startswith(('core.', 'anchor.'))}
    _weights(shared, weights)
    if not all(_same(t, weights[k]) for k, t in shared.state_dict().items()):
        raise ValueError('Fork weight mismatch')
    if stream is not None:
        _resume_stream(stream, state)
