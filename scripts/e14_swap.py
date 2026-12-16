"""14D only: eight single swaps and nine controls; join incumbents from C/S."""
import torch

from scripts import d13_data, e14_decode, e14_metrics, e14_mod, e14_scoring
from trashpanda.cognition import tasks
from trashpanda.cognition.training import pad_fields, weight_hash


_ROLES = tuple((role, lang) for role in ('encoder', 'decoder') for lang in e14_mod.LANGS)


def _routes():
    routes = {'structured-original': dict(encoder='structured', decoder='original')}
    for lang in e14_mod.LANGS:
        for version in ('incumbent', 'fresh'):
            name = f'{version}-{lang}'
            routes[f'structured-{name}'] = dict(encoder='structured', decoder=name)
            routes[f'{name}-original'] = dict(encoder=name, decoder='original')
        for dst in e14_mod.LANGS:
            routes[f'encoder-{lang}-{dst}'] = dict(encoder=f'fresh-{lang}', decoder=f'incumbent-{dst}')
            routes[f'decoder-{lang}-{dst}'] = dict(encoder=f'incumbent-{lang}', decoder=f'fresh-{dst}')
    return routes


def _partners(model, prefix, components):
    if model.arm != 'S' or prefix.arm != 'prefix' or set(components) != set(_ROLES):
        raise ValueError('Expected S, its prefix and four replacements')
    parts = dict(core=model.core, anchor=model.anchor, original=prefix.reference,
                 prefix_core=prefix.core, prefix_anchor=prefix.anchor)
    for role, lang in _ROLES:
        incumbent = model.get_submodule(f'{role}_{lang}')
        fresh = components[role, lang]
        if type(fresh) is not type(incumbent):
            raise ValueError('Wrong replacement role')
        parts[f'{role}-incumbent-{lang}'] = incumbent
        parts[f'{role}-fresh-{lang}'] = fresh
    hashes = {key: weight_hash(part) for key, part in parts.items()}
    if (any(hashes[k] != hashes['prefix_' + k] for k in ('core', 'anchor'))
            or model.anchor.arm != 'separate' or prefix.anchor.arm != 'separate'):
        raise ValueError('S does not match prefix')
    seen = set()
    for key, part in parts.items():
        if key in ('prefix_core', 'prefix_anchor'):
            continue
        storage = {p.untyped_storage().data_ptr() for p in part.parameters()}
        if seen & storage:
            raise ValueError('Aliased component weights')
        seen.update(storage)
        if key not in ('core', 'anchor'):
            expected = e14_mod._reference_vocab() if key == 'original' else d13_data.tokenizer(key[-2:])
            tok = part.tokenizer
            if (tok.identity, tok.words, tok.ids) != (expected.identity, expected.words, expected.ids):
                raise ValueError('Unexpected tokenizer')
            hashes[key + '-tokenizer'] = tok.identity
    return parts, hashes


def _decode(decoder, answer, name):
    for out in decoder.decode(answer):
        text = out.text
        if name == 'original':
            # The reference emits bare IDs. Admit only exact symbols, never an ID
            # embedded in a phrase; map to canonical EN for the shared mask reducer.
            text = d13_data.answer(text, 'en') if text in d13_data.SYMBOLS else ''
        yield text, out.exhausted


def _language(name):
    return 'en' if name == 'original' else name[-2:]


def _calibrate(decoder, ideal, name):
    correct = form = exhausted = 0
    outputs = _decode(decoder, ideal, name)
    for i, ((text, done), gold) in enumerate(zip(outputs, d13_data.SYMBOLS, strict=True)):
        if done:
            exhausted |= 1 << i
        else:
            symbol, canonical = d13_data.parse(text, _language(name))
            correct |= (symbol == gold) << i
            form |= canonical << i
    return dict(correct=correct.bit_count(), form=form.bit_count(), exhausted=exhausted.bit_count(),
                bits=f'{correct:04x}', form_bits=f'{form:04x}', exhausted_bits=f'{exhausted:04x}')


def _source(model, parts, name, batch):
    if name == 'structured':
        fields = pad_fields([tasks.structured_rows(t, 32) for t in batch], model.config.wire.input_slots)
        return e14_mod._run(model, model.anchor.inputs(fields)).answer
    # A read-only route view has exactly one encoder and no decoder. Never
    # install a replacement on the parent, even transiently or on exceptions.
    view = torch.nn.Module()
    view.arm, view.config, view.core = model.arm, model.config, model.core
    lang = _language(name)
    view.add_module('encoder_' + lang, parts['encoder-' + name])
    return e14_decode._source_answer(view.eval(), batch, lang)


@torch.inference_mode()
def score(model, prefix, components, panel):
    """Use the C/S panel order, batch size and terminal bit convention."""
    groups = panel['worlds']
    if set(groups) != set(e14_scoring.GROUPS) or any(
            len(group) != e14_scoring.WORLDS or any(len(q) != 4 for q in group) for group in groups.values()):
        raise ValueError('Expected terminal quartets per task')
    parts, hashes = _partners(model, prefix, components)
    modes = {m: m.training for root in (model, prefix, *components.values()) for m in root.modules()}
    routes = _routes()
    decoders = {k.removeprefix('decoder-'): v for k, v in parts.items()
                if k == 'original' or k.startswith('decoder-')}
    try:
        for root in (model, prefix, *components.values()):
            root.eval()
        ids = torch.tensor([tasks.ANSWERS.index(s) for s in d13_data.SYMBOLS], device=model.core.initial.device)
        ideal = model.anchor.answers(ids)
        calibration = {name: _calibrate(decoder, ideal, name) for name, decoder in decoders.items()}
        cells = {}
        for task, worlds in groups.items():
            rows = [row for quartet in worlds for row in quartet]
            outputs = {key: [] for key in routes}
            for i in range(0, len(rows), 512):
                batch = rows[i:i + 512]
                for src in dict.fromkeys(route['encoder'] for route in routes.values()):
                    answer = _source(model, parts, src, batch)
                    for key, route in routes.items():
                        if route['encoder'] == src:
                            dst = route['decoder']
                            outputs[key].extend(_decode(decoders[dst], answer, dst))
            gold = [tasks.execute(row)[0] for row in rows]
            cells[task] = {k: e14_metrics._cell(outputs[k], gold, _language(r['decoder']), terminal=True)
                           for k, r in routes.items()}
        return dict(cells=cells, routes=routes, calibration=calibration, partner_hashes=hashes)
    finally:
        for module, training in modes.items():
            module.training = training
        if _partners(model, prefix, components) != (parts, hashes):
            raise RuntimeError('Scoring changed a partner')
