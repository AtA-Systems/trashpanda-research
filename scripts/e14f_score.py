"""14F v2 in-memory terminal scoring. No panel access, fitting or claim handling."""
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager

import torch

from scripts import d13_data, e14_mod, e14_swap, role_core
from scripts.e14f_design import QUESTIONS
from trashpanda.cognition import tasks
from trashpanda.cognition.training import weight_hash


_WORLDS = 256
_MAIN = {f'{src}-{dst}': dict(encoder=f'incumbent-{src}', decoder=f'incumbent-{dst}')
         for src in ('en', 'es') for dst in ('en', 'es')}
_ROUTES = {'main': _MAIN, 'replacement': e14_swap._routes()}
_CALIBRATE = {'main': ('incumbent-en', 'incumbent-es'),
              'replacement': ('fresh-en', 'fresh-es', 'original')}


def routes(scope):
    """Return a fresh route manifest; never install replacements on the parent."""
    if scope not in _ROUTES:
        raise ValueError('Unknown scoring scope')
    return {name: route.copy() for name, route in _ROUTES[scope].items()}


def _partners(scope, model, prefix, components):
    replacement = scope == 'replacement'
    expected_roles = set(e14_swap._ROLES) if replacement else set()
    valid_prefix = getattr(prefix, 'arm', None) == 'prefix' if replacement else prefix is None
    if (getattr(model, 'arm', None) != 'S' or not valid_prefix
            or not isinstance(components, Mapping) or set(components) != expected_roles):
        raise ValueError('Unexpected model, prefix or components for scope')
    parts = dict(core=model.core, anchor=model.anchor)
    if replacement:
        parts.update(original=prefix.reference, prefix_core=prefix.core, prefix_anchor=prefix.anchor)
    for role, lang in e14_swap._ROLES:
        parts[f'{role}-incumbent-{lang}'] = model.get_submodule(f'{role}_{lang}')
        if replacement:
            parts[f'{role}-fresh-{lang}'] = components[role, lang]

    hashes, seen = {}, set()
    for name, part in parts.items():
        if name in ('core', 'prefix_core'):
            if type(part) is not e14_mod.Core:
                raise ValueError('Unexpected core')
        elif name in ('anchor', 'prefix_anchor'):
            if type(part) is not role_core.BankedAnchor or part.arm != 'separate':
                raise ValueError('Unexpected Anchor')
        else:
            encoder = name.startswith('encoder-')
            if type(part) is not (e14_mod.TextEncoder if encoder else e14_mod.TextDecoder):
                raise ValueError('Wrong component role')
            if not encoder and part.MAX_OUTPUT != 8:
                raise ValueError('Unexpected decoder ceiling')
            expected = e14_mod._reference_vocab() if name == 'original' else d13_data.tokenizer(name[-2:])
            tok = part.tokenizer
            if (type(tok) is not type(expected) or tok.identity != expected.identity
                    or tok.words != expected.words or tok.ids != expected.ids):
                raise ValueError('Unexpected tokenizer')
            hashes[name + '-tokenizer'] = tok.identity

        # Check storage, not tensor identity: distinct Parameters may be views.
        finite = []
        for tensor in part.state_dict().values():
            storage = (tensor.device, tensor.untyped_storage().data_ptr())
            if storage in seen:
                raise ValueError('Aliased component weights')
            seen.add(storage)
            finite.append(torch.isfinite(tensor).all())
        if not torch.stack(finite).all():
            raise ValueError('Nonfinite component weights')
        hashes[name] = weight_hash(part)
    if replacement and any(hashes[k] != hashes['prefix_' + k] for k in ('core', 'anchor')):
        raise ValueError('S does not match prefix')
    return parts, hashes


@contextmanager
def _trace(parts):
    """Observe actual forwards, including the method-based Core and Anchor paths."""
    events = []

    def watch(name, module):
        def record(active, args, output):
            if active.training:
                raise ValueError('Training module active during scoring')
            if name.startswith('encoder-'):
                slots, logits = output
                if not torch.isfinite(logits).all() or not torch.isfinite(slots.values).all():
                    raise ValueError('Nonfinite encoder output')
            # Bind every greedy step to this batch's answer, not a cached or ideal one.
            if name == 'original' or name.startswith('decoder-'):
                events.append((name, id(args[0])))
            else:
                events.append(name)
        stack.enter_context(module.register_forward_hook(record))

    with ExitStack() as stack:
        for name, part in parts.items():
            if name in ('anchor', 'prefix_anchor'):
                watch(name + '.inputs', part.input_projection)
                watch(name + '.answers', part.answer_projection)
            elif name in ('core', 'prefix_core'):
                watch(name, part.block)
            else:
                watch(name, part)
        yield events


def _check(events, expected):
    if events != expected:
        raise ValueError('Unexpected active modules on scoring route')
    events.clear()


def _decoder_key(name):
    return 'original' if name == 'original' else 'decoder-' + name


def _check_decoder(events, name, answer):
    if not 1 <= len(events) <= 8:
        raise ValueError('Missing or excessive decoder steps')
    _check(events, [(_decoder_key(name), id(answer))] * len(events))


def _cell(outputs, gold, dst, arity):
    """World i is bit i, independently in each question-position channel."""
    if len(gold) != _WORLDS * arity:
        raise ValueError('Incomplete task')
    correct, form, exhausted = ([0] * arity for _ in range(3))
    for index, ((text, done), answer) in enumerate(zip(outputs, gold, strict=True)):
        world, question = divmod(index, arity)
        bit = 1 << world
        if done:
            exhausted[question] |= bit
            continue
        symbol, canonical = d13_data.parse(text, dst)
        if symbol == answer:
            correct[question] |= bit
        if canonical:
            form[question] |= bit
    paired = correct[0] & correct[1]
    cell = dict(correct=[f'{n:064x}' for n in correct], form=[f'{n:064x}' for n in form],
                exhausted=[f'{n:064x}' for n in exhausted], paired=f'{paired:064x}')
    if arity == 4:
        cell['all_four'] = f'{paired & correct[2] & correct[3]:064x}'
    return cell


def _generate(model, parts, plan, events, rows):
    outputs = {key: [] for key in plan}
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        for src in dict.fromkeys(route['encoder'] for route in plan.values()):
            answer = e14_swap._source(model, parts, src, batch)
            source = 'anchor.inputs' if src == 'structured' else 'encoder-' + src
            _check(events, [source] + ['core'] * 8)
            for key, route in plan.items():
                if route['encoder'] != src:
                    continue
                dst = route['decoder']
                decoded = list(e14_swap._decode(parts[_decoder_key(dst)], answer, dst))
                _check_decoder(events, dst, answer)
                if len(decoded) != len(batch):
                    raise ValueError('Incomplete route batch')
                outputs[key].extend(decoded)
    return outputs


@torch.inference_mode()
def score(scope, model, prefix, components, groups):
    """Score one scope on already verified, acceptance-ordered task objects."""
    plan = routes(scope)
    if plan != _ROUTES[scope]:
        raise ValueError('Changed scoring routes')
    if not isinstance(groups, Mapping) or set(groups) != set(QUESTIONS) or any(
            len(groups[g]) != _WORLDS or any(len(cases) != arity for cases in groups[g])
            for g, arity in QUESTIONS.items()):
        raise ValueError('Unexpected task inventory, world count or question arity')
    parts, hashes = _partners(scope, model, prefix, components)
    roots = (model,) if scope == 'main' else (model, prefix, *components.values())
    modes = {module: module.training for root in roots for module in root.modules()}
    calibration, cells = {}, {}
    try:
        for root in roots:
            root.eval()
        with _trace(parts) as events:
            ids = torch.tensor([tasks.ANSWERS.index(s) for s in d13_data.SYMBOLS],
                               device=model.core.initial.device)
            ideal = model.anchor.answers(ids)
            _check(events, ['anchor.answers'])
            for name in _CALIBRATE[scope]:
                calibration[name] = e14_swap._calibrate(parts[_decoder_key(name)], ideal, name)
                _check_decoder(events, name, ideal)
            for task, arity in QUESTIONS.items():
                rows = [row for cases in groups[task] for row in cases]
                outputs = _generate(model, parts, plan, events, rows)
                # Gold never enters a route, even on the structured controls.
                gold = [tasks.execute(row)[0] for row in rows]
                cells[task] = {key: _cell(outputs[key], gold, e14_swap._language(route['decoder']), arity)
                               for key, route in plan.items()}
    finally:
        for module, training in modes.items():
            module.training = training
        try:
            current, after = _partners(scope, model, prefix, components)
        except (AttributeError, KeyError, ValueError) as exc:
            raise RuntimeError('Scoring changed a partner') from exc
        if current != parts or after != hashes:
            raise RuntimeError('Scoring changed a partner')
    return dict(cells=cells, routes=plan, calibration=calibration, partner_hashes=hashes, after_hashes=after)
