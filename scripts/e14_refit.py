"""14D: fit one new language role against the C/S parent's frozen Anchor."""
import hashlib
import random
import time

import torch
from torch.nn import functional as F

from scripts import d13_data, e14_lock, e14_mod as mod, e14_plan as plan, e14_state as state
from scripts import e14_worker as worker
from scripts.e14_profile import ROUTES, fingerprint
from scripts.e14_stream import Stream
from trashpanda.cognition import tasks
from trashpanda.cognition.language import Tokenizer
from trashpanda.cognition.objectives import alignment, language_loss
from trashpanda.cognition.training import pad_fields


def _parent(t):
    if not any(state._same(t, row) for row in e14_lock.refits()):
        raise ValueError('Refit trial drift')
    return next(row for row in e14_lock.jobs() if row['key'] == t['parent_key'])


def checks(t):
    # Use the non-S durability interval, not calibration S's 4,000-step interval.
    return plan.checks(dict(t, arm='14D'))


def module_sha(module):
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _fresh(t, device):
    model = mod.build('S', t['seed'], device, batch_size=t['size'])
    return model.get_submodule(t['role'] + '_' + t['language']), model.anchor


class _Replay(Stream):
    """Keep the parent's absolute route clock but start new decks at the fork."""
    def __init__(self, pools, t, parent):
        super().__init__(pools, 100000 + t['seed'], t['size'])
        self.step = t['start']
        self.route_seed = parent['sampler_seed']
        self.index = 0 if t['role'] == 'encoder' else 1
        self.language = t['language']

    def next(self):
        block, offset = divmod(self.step, 4)
        routes = list(ROUTES)
        random.Random(f'{self.route_seed}:routes:{block}').shuffle(routes)
        route = routes[offset]
        self.step += 1
        if route[self.index] != self.language:
            return None
        src = route[0]
        return [task for group in d13_data.GROUPS for i in self._draw((src, group))
                for task in self.pools[src][group][i]]


def _loss(role, anchor, t, batch):
    if len(batch) != t['size'] or any(row['family'] not in ('graph', 'variables')
                                     or len(row.get('labels', ())) > 2 for row in batch):
        raise ValueError('Invalid refit batch')
    device = next(role.parameters()).device
    lang = t['language']
    if t['role'] == 'encoder':
        inputs = anchor.inputs(pad_fields([tasks.structured_rows(row, 32) for row in batch], 32))
        tokens = role.tokenizer.batch([tasks.render(row, lang, 0) for row in batch])
        if tokens.size(1) > mod.INPUT_LENGTH or (tokens == Tokenizer.UNK).any():
            raise ValueError('Input overflow or unknown word')
        slots, logits = role(F.pad(tokens, (0, mod.INPUT_LENGTH - tokens.size(1))).to(device))
        return alignment(slots, inputs).mean() + F.binary_cross_entropy_with_logits(logits, inputs.valid.float())
    answers = [tasks.execute(row)[0] for row in batch]
    ids = torch.tensor([tasks.ANSWERS.index(a) for a in answers], device=device)
    target = role.tokenizer.batch([d13_data.answer(a, lang) for a in answers]).to(device)
    return language_loss(role(anchor.answers(ids), target[:, :-1]), target[:, 1:]).mean()


def _verify_role(role, row):
    if row['component_sha'] != module_sha(role) or row['tokenizer_sha'] != role.tokenizer.identity:
        raise ValueError('Refit component identity mismatch')


def load_component(path, identity, sha, device):
    """Return the terminal role with parent_sha for comparison against the seal."""
    t = identity['trial']
    _parent(t)
    if set(identity) != {'trial', 'base', 'step'} or identity['step'] != t['end']:
        raise ValueError('Nonterminal refit')
    saved = state._read(path, identity, sha)
    history = saved['history']
    if ([row['step'] for row in history] != checks(t)[0] or history[-1]['updates'] != t['updates']
            or saved['stream']['step'] != t['end'] or saved['stream']['seed'] != 100000 + t['seed']
            or any(len({row[k] for row in history}) != 1
                   for k in ('parent_sha', 'anchor_sha', 'tokenizer_sha'))):
        raise ValueError('Incomplete refit')
    role, _ = _fresh(t, device)
    state._weights(role, saved['weights'])
    _verify_role(role, history[-1])
    role.parent_sha = history[-1]['parent_sha']
    return role.eval().requires_grad_(False)


def run(request, pools, device, root):
    t, base, receipt = request['trial'], request['base'], request['parent']
    parent = _parent(t)
    identity = dict(base=base, trial=parent, step=t['end'])
    if not state._same(receipt['identity'], identity):
        raise ValueError('Wrong C/S parent or deadline')
    parent_sha = receipt['sha']
    saved = state._read(root / (parent_sha + '.pt'), identity, parent_sha)
    if (saved['layout']['arm'] != 'S' or saved['stream']['step'] != t['end']
            or saved['stream']['seed'] != parent['sampler_seed'] or saved['stream']['size'] != t['size']):
        raise ValueError('Expected terminal S checkpoint')
    random.seed(t['seed'])
    torch.manual_seed(t['seed'])
    role, anchor = _fresh(t, device)
    state._weights(anchor, {k.removeprefix('anchor.'): v for k, v in saved['weights'].items()
                            if k.startswith('anchor.')})
    del saved
    anchor.eval().requires_grad_(False)
    provenance = dict(parent_sha=parent_sha, anchor_sha=module_sha(anchor), tokenizer_sha=role.tokenizer.identity)
    opt = torch.optim.AdamW(role.parameters(), lr=parent['recipe'][0], weight_decay=parent['recipe'][2],
                            foreach=False)
    initial = fingerprint(role, opt)
    stream = _Replay(pools, t, parent)
    points, saves = checks(t)
    history, updates = [], 0
    incoming = request.get('incoming')
    if incoming:
        ident = incoming['identity']
        step = ident['step']
        if (not state._same(ident, dict(base=base, trial=t, step=step)) or step not in saves
                or step >= t['end'] or incoming.get('fork') or incoming.get('initial', initial) != initial):
            raise ValueError('Wrong refit recovery boundary or deadline')
        sha = incoming['sha']
        history = state.restore(root / (sha + '.pt'), model=role, opt=opt, stream=stream,
                                identity=ident, sha256=sha)
        if ([r['step'] for r in history] != [s for s in points if s <= step]
                or any(r[k] != v for r in history for k, v in provenance.items())
                or not state._same(incoming.get('history', history), history)):
            raise ValueError('Refit history or parent mismatch')
        _verify_role(role, history[-1])
        replay = _Replay(pools, t, parent)
        for row in history:
            while replay.step < row['step']:
                updates += replay.next() is not None
            if updates != row['updates']:
                raise ValueError('Changed route count')
        if not state._same(stream.state_dict(), replay.state_dict()):
            raise ValueError('Changed refit deck')

    validation = [row for i in range(t['size'] // 8) for g in d13_data.GROUPS
                  for row in pools['validation'][g][i][:2]]
    worker.emit('ready', key=t['key'], step=stream.step, initial=initial)
    total, last = 0., updates
    begin = time.perf_counter()
    while stream.step < t['end']:
        if time.time() >= base['deadline'] - 180:
            raise TimeoutError('Immutable deadline')
        batch = stream.next()
        step = stream.step
        if batch is not None:
            opt.param_groups[0]['lr'] = plan.rate(parent, step)
            opt.zero_grad(set_to_none=True)
            loss = _loss(role, anchor, t, batch)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite local loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(role.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.item()
            updates += 1
        if step not in points:
            continue
        now = time.perf_counter()
        role.eval()
        with torch.no_grad():
            value = _loss(role, anchor, t, validation)
        role.train()
        if not torch.isfinite(value) or module_sha(anchor) != provenance['anchor_sha']:
            raise ValueError('Nonfinite validation or changed Anchor')
        if step == t['end'] and updates != t['updates']:
            raise ValueError('Wrong role exposure')
        history.append(dict(step=step, updates=updates, loss=value.item(), paired=None, all_four=None,
                            train_loss=total/(updates-last) if updates > last else None,
                            train_seconds=now-begin, validation_seconds=time.perf_counter()-now,
                            component_sha=module_sha(role), **provenance))
        worker.emit('validation', key=t['key'], step=step, loss=value.item(), paired=None, all_four=None)
        if step in saves:
            identity = dict(base=base, trial=t, step=step)
            path = root / f'{t["key"]}-{step}.pt'
            sha = state.save(path, model=role, opt=opt, stream=stream, history=history, identity=identity)
            worker.publish(path, sha, identity, history, initial)
            if step == t['end']:
                terminal_path = root / (sha + '.pt')
                path.replace(terminal_path)
                fitted = load_component(terminal_path, identity, sha, device)
                _verify_role(fitted, history[-1])
            else:
                path.unlink()
        total, last = 0., updates
        begin = time.perf_counter()
    worker.emit('done', key=t['key'], initial=initial, terminal=fingerprint(role, opt),
                updates=updates, component_sha=history[-1]['component_sha'], **provenance)
