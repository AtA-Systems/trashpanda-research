"""Detached 14G post-seal audit. Only the caller supplies weights and validation rows."""
import torch
import torch.nn.functional as F

from scripts import d13_data, e14_mod, e14e_diagnostic as surgery, e14e_plan, e14e_sweep
from scripts import e14g_diagnostic as d
from scripts.e14f_identity import require
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.training import pad_fields, weight_hash


def _equal(a, b):
    return a.dtype == b.dtype and torch.equal(a, b)


def _other_rows(a, b, slot, axis):
    return all(_equal(a.narrow(axis, start, n), b.narrow(axis, start, n))
               for start, n in ((0, slot), (slot+1, 31-slot)))


def _weights(source, component, slot):
    before, after = source.state_dict(), component.state_dict()
    require(before.keys() == after.keys() and before['queries'].shape[0] == 32 and
            all(x.shape == after[k].shape for k, x in before.items()), 'Encoder structure drift')
    return all(_other_rows(x, after[k], slot, 0) if k == 'queries' else _equal(x, after[k])
               for k, x in before.items())


def _encode(encoder, tokens):
    slots, logits = encoder(tokens)
    require(torch.isfinite(slots.values).all() and torch.isfinite(logits).all(), 'Nonfinite encoder')
    return slots, logits


def _measure(anchor, rows, slots, logits):
    target = anchor.inputs(pad_fields([tasks.structured_rows(x, 32) for x in rows], 32))
    valid = target.valid
    align, mse = e14e_sweep.slot_loss(slots.values, target.values, valid)
    loss = align + F.binary_cross_entropy_with_logits(logits, valid.float())
    require(torch.isfinite(loss), 'Nonfinite local loss')
    counts = valid.sum(0)
    return dict(loss=loss.item(), mse=(mse.sum(0)/counts.clamp_min(1)).tolist(),
                valid=counts.tolist(), wrong_validity=int(((logits >= 0) != valid).sum()))


def _local(groups):
    result = dict(groups=groups, loss=sum(r['loss'] for r in groups.values())/len(groups),
                  max_slot_mse=max(max(r['mse']) for r in groups.values()),
                  wrong_validity=sum(r['wrong_validity'] for r in groups.values()))
    result['certified'] = e14e_plan.certified(result)
    return result


def _cell(outputs, gold, dst, arity):
    result = d.cell(outputs, gold, dst, arity)
    form, exhausted = [0, 0], [0, 0]
    for j, (text, stop) in enumerate(outputs):
        world, pos = divmod(j, arity)
        if pos >= 2:
            continue
        if stop:
            exhausted[pos] |= 1 << world
        elif d13_data.parse(text, dst)[1]:
            form[pos] |= 1 << world
    result.update(form_bits=[f'{m:024x}' for m in form], exhausted_bits=[f'{m:024x}' for m in exhausted])
    return result


def _decode(parent, encoded, outputs, name):
    slots = e14_mod._predicted(*encoded)
    for j in range(0, len(slots.valid), 32):
        batch = Slots(slots.values[j:j+32], slots.valid[j:j+32])
        for dst, items in surgery._decode(parent, batch).items():
            outputs[dst][name].extend(items)


@torch.inference_mode()
def evaluate(parent, source, component, lang, slot, pools, row_only):
    """Audit S and V independently. Isolation is a measured flag, not an arm label."""
    require(lang in e14_mod.LANGS and (not row_only or slot in (1, 17)), 'Invalid audit route')
    incumbent = parent.get_submodule('encoder_'+lang)
    tok = component.tokenizer
    require(all(enc.tokenizer.ids == tok.ids for enc in (source, incumbent)), 'Vocabulary drift')
    modules = dict(parent_sha=parent, source_sha=source, component_sha=component, anchor_sha=parent.anchor)
    hashes = {key: weight_hash(module) for key, module in modules.items()}
    isolated = _weights(source, component, slot) if row_only else None
    screen, audit, cells = {}, {}, {}
    for group in d.design.TASKS:
        worlds = pools['validation'][group]
        require(len(worlds) == 128 and all(len(w) == 4 for w in worlds), 'Expected 128 quartets')
        outputs = {dst: dict(incumbent=[], refit=[]) for dst in e14_mod.LANGS}
        blocks = [(screen, worlds[:32], 0), (audit, worlds[32:], 0)]
        if group != 'one':
            blocks.append((None, worlds[32:], 2))
        for stats, partition, offset in blocks:
            rows = [x for w in partition for x in w[offset:offset+2]]
            tokens = tok.batch([tasks.render(x, lang, 0) for x in rows])
            require(tokens.size(1) <= 32 and not (tokens == tok.UNK).any(), 'Token coverage')
            tokens = F.pad(tokens, (0, 32-tokens.size(1))).to(component.queries.device)
            current, logits = _encode(component, tokens)
            if row_only:
                old, original_logits = _encode(source, tokens)
                isolated &= _other_rows(old.values, current.values, slot, 1)
                isolated &= _other_rows(original_logits, logits, slot, 1)
            if stats is not None:
                stats[group] = _measure(parent.anchor, rows, current, logits)
            if stats is not screen:
                _decode(parent, _encode(incumbent, tokens), outputs, 'incumbent')
                _decode(parent, (current, logits), outputs, 'refit')

        # Undo the separate A/B and edit batches before assigning world bits.
        arity = 2 if group == 'one' else 4
        gold = [tasks.execute(x)[0] for w in worlds[32:] for x in w[:arity]]
        order = [2*i+p%2+(p//2)*192 for i in range(96) for p in range(arity)]
        cells[group] = {dst: {k: _cell([items[i] for i in order], gold, dst, arity)
                              for k, items in variants.items()} for dst, variants in outputs.items()}
    for key, module in modules.items():
        require(weight_hash(module) == hashes[key], 'Audit weight drift: '+key)
    return dict(S=_local(screen), V=_local(audit), cells=cells, isolated=isolated, **hashes)
