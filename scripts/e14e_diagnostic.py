"""Offline 14E validation-only postmortem. Slot numbers are zero-based.

Each parent JSON contains languages -> task -> diagnostics and semantic cells.
Slot arrays follow wire order. Attention is [query, head, token position],
including BOS/EOS; fact triples start at fact_start + 4 * slot. Semantic bits
use validation world order (LSB first), as in e14_metrics.
"""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from scripts import d13_data, e14_lock, e14_metrics, e14_mod as mod, e14_refit, e14_state, e14_worker
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Tokenizer
from trashpanda.cognition.training import pad_fields

BATCH = 16
QUERIES = (0, 1, 2)


def _uses(row, slot=1):
    if row['family'] == 'variables':
        return row['instructions'][slot][1] == row['target']  # independent set instructions
    node = row['start']
    for label in row['labels']:
        (index, node), = [(i, dst) for i, (src, edge, dst) in enumerate(row['edges'])
                          if (src, edge) == (node, label)]
        if index == slot:
            return True
    return False


def _encode(encoder, rows, lang):
    tokens = encoder.tokenizer.batch([tasks.render(row, lang, 0) for row in rows])
    if tokens.size(1) > mod.INPUT_LENGTH or (tokens == Tokenizer.UNK).any():
        raise ValueError('Input overflow or unknown word')
    tokens = F.pad(tokens, (0, mod.INPUT_LENGTH - tokens.size(1)))
    # Observe the actual pool inputs without changing its production SDPA path.
    captured = []
    hook = encoder.pool.register_forward_pre_hook(lambda module, args: captured.append(args))
    try:
        full, logits = encoder(tokens)
    finally:
        hook.remove()
    (queries, keys, values), = captured
    _, weights = encoder.pool(queries[:, QUERIES], keys, values, key_padding_mask=tokens == Tokenizer.PAD,
                              need_weights=True, average_attn_weights=False)
    return Slots(full.values, mod._predicted(full, logits).valid), logits, weights.transpose(1, 2)


def _splice(base, donor, slot, part):
    # Keep pre-mask payloads until after surgery: a mask-only repair must expose
    # the recipient's own prediction, not a zero or an oracle value.
    values, valid = base.values.clone(), base.valid.clone()
    if part in ('values', 'both'):
        values[:, slot] = donor.values[:, slot]
    if part in ('mask', 'both'):
        valid[:, slot] = donor.valid[:, slot]
    return Slots(values, valid)


def _conditions(refit, incumbent, anchor):
    yield 'refit', refit
    yield 'incumbent', incumbent
    for part in ('values', 'mask', 'both'):
        yield 'repair_' + part, _splice(refit, anchor, 1, part)
        yield 'transfer_' + part, _splice(refit, incumbent, 1, part)
        yield 'reverse_' + part, _splice(incumbent, refit, 1, part)
    yield 'control_slot0', _splice(refit, anchor, 0, 'both')


def _decode(model, slots):
    masked = Slots(slots.values.masked_fill(~slots.valid[..., None], 0), slots.valid)
    answer = mod._run(model, masked).answer
    return {dst: [(out.text, out.exhausted) for out in model.get_submodule('decoder_' + dst).decode(answer)]
            for dst in mod.LANGS}


def _measure(encoded, anchor):
    slots, logits, attention = encoded
    valid = anchor.valid
    return dict(target_valid=valid.sum(0), predicted_valid=slots.valid.sum(0),
                false_negative=(valid & ~slots.valid).sum(0), false_positive=(~valid & slots.valid).sum(0),
                logit=logits.sum(0), mse=((slots.values - anchor.values).square().mean(-1) * valid).sum(0),
                attention=attention.sum(0), entropy=torch.special.entr(attention).sum(-1).sum(0))


def _means(total, count, start):
    n = total['target_valid']
    result = {k: v.tolist() for k, v in total.items()}
    result['mse'] = [x / m if m else None for x, m in zip(result['mse'], n.tolist())]
    for k in ('logit', 'attention', 'entropy'):
        result[k] = (total[k] / count).tolist()
    result['fact_mass'] = {str(i): (total['attention'][..., start+4*i:start+4*i+3].sum(-1) / count).tolist()
                           for i in QUERIES if n[i]}
    return result


def _semantic(outputs, gold, dst, uses):
    cell = e14_metrics._cell(outputs, gold, dst)
    bits = {k: int(v, 16) for k, v in cell['bits'].items()}
    cell['paired_accuracy'] = cell['paired'] / len(uses)
    strata = {}
    for name, predicate in [('neither', lambda n: n == 0), ('one', lambda n: n == 1),
                            ('both', lambda n: n == 2), ('any', lambda n: n > 0)]:
        indices = [i for i, pair in enumerate(uses) if predicate(sum(pair))]
        correct = sum((bits['paired'] >> i) & 1 for i in indices)
        strata[name] = dict(worlds=len(indices), paired=correct,
                            paired_accuracy=correct / len(indices) if indices else None)
    cell['pair_slot1'] = strata
    for flag, name in [(True, 'uses_slot1'), (False, 'avoids_slot1')]:
        hits = [(bits[q] >> i) & 1 for i, pair in enumerate(uses)
                for q, use in zip(('a', 'b'), pair) if use == flag]
        cell[name] = dict(n=len(hits), correct=sum(hits), accuracy=sum(hits)/len(hits) if hits else None)
    return cell


@torch.inference_mode()
def _task(model, refit, lang, worlds):
    rows = [row for quartet in worlds for row in quartet]
    gold = [tasks.execute(row)[0] for row in rows]
    uses = [tuple(map(_uses, quartet[:2])) for quartet in worlds]
    start = 5 if rows[0]['family'] == 'variables' else 6 + len(rows[0]['labels'])
    totals, outputs = {}, {}
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i+BATCH]
        anchor = model.anchor.inputs(pad_fields([tasks.structured_rows(t, 32) for t in batch], 32))
        fresh = _encode(refit, batch, lang)
        old = _encode(model.get_submodule('encoder_' + lang), batch, lang)
        for name, encoded in [('refit', fresh), ('incumbent', old)]:
            stats = _measure(encoded, anchor)
            if name not in totals:
                totals[name] = stats
            else:
                for key, value in stats.items():
                    totals[name][key] += value
        # Identical masks often make several interventions exact duplicates.
        cache = []
        for name, slots in _conditions(fresh[0], old[0], anchor):
            for previous, predictions in cache:
                if torch.equal(previous.valid, slots.valid) and torch.equal(previous.values, slots.values):
                    break
            else:
                predictions = _decode(model, slots)
                cache.append((slots, predictions))
            dest = outputs.setdefault(name, {dst: [] for dst in mod.LANGS})
            for dst in mod.LANGS:
                dest[dst].extend(predictions[dst])
    semantic = {name: {dst: _semantic(values, gold, dst, uses) for dst, values in routes.items()}
                for name, routes in outputs.items()}
    for name, routes in semantic.items():
        baseline = 'incumbent' if name.startswith('reverse_') else 'refit'
        for dst, cell in routes.items():
            before = int(semantic[baseline][dst]['bits']['paired'], 16)
            after = int(cell['bits']['paired'], 16)
            cell['change'] = dict(baseline=baseline, recovered=(after & ~before).bit_count(),
                                  lost=(before & ~after).bit_count())
    return dict(rows=len(rows), worlds=len(worlds), fact_start=start, queries=QUERIES,
                diagnostics={k: _means(v, len(rows), start) for k, v in totals.items()}, semantic=semantic)


def _parent(inputs, trial, receipt):
    saved = e14_state._read(inputs / trial['key'] / 'state.pt', receipt['identity'], receipt['sha'])
    if saved['layout']['arm'] != 'S' or saved['stream']['step'] != trial['end']:
        raise ValueError('Expected terminal S checkpoint')
    model = mod.build('S', trial['seed'], 'cpu', batch_size=trial['size'])
    e14_state._weights(model, saved['weights'])
    return model.eval().requires_grad_(False)


def _publish(path, report):
    f = tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(report, f, allow_nan=False, separators=(',', ':'))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _complete(path, provenance):
    if not path.exists():
        return False
    try:
        report = json.loads(path.read_text())
        return (report['provenance'] == provenance and set(report['languages']) == set(mod.LANGS)
                and all(set(groups) == set(d13_data.GROUPS) for groups in report['languages'].values())
                and report['digest'] == e14_lock.digest(report['languages']))
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def run(inputs, pools, out):
    manifest = json.loads((inputs / 'manifest.json').read_text())
    parents = [t for t in e14_lock.jobs() if t['endpoint'] == 'C' and t['arm'] == 'S']
    refits = {(t['parent_key'], t['language']): t for t in e14_lock.refits() if t['role'] == 'encoder'}
    base = manifest[parents[0]['key']]['identity']['base']
    e14_lock.check_base(base)
    for t in [*parents, *refits.values()]:
        rec = manifest[t['key']]
        if not e14_state._same(rec['identity'], dict(base=base, trial=t, step=t['end'])):
            raise ValueError('Wrong terminal identity: ' + t['key'])
    out.mkdir(parents=True, exist_ok=True)
    validation = None
    for parent in parents:
        key = parent['key']
        path = out / (key + '.json')
        hashes = {t['key']: manifest[t['key']]['sha'] for t in [parent, *(refits[key, l] for l in mod.LANGS)]}
        provenance = dict(schema=1, split='validation', support=e14_lock.SUPPORT, parent=key, hashes=hashes)
        if _complete(path, provenance):
            continue
        if validation is None:
            validation = e14_worker.load(pools)['validation']
        model = _parent(inputs, parent, manifest[key])
        languages = {}
        for lang in mod.LANGS:
            child = refits[key, lang]['key']
            rec = manifest[child]
            encoder = e14_refit.load_component(inputs / child / 'state.pt', rec['identity'], rec['sha'], 'cpu')
            if encoder.parent_sha != hashes[key]:
                raise ValueError('Refit parent mismatch: ' + child)
            languages[lang] = {g: _task(model, encoder, lang, validation[g]) for g in d13_data.GROUPS}
            del encoder
        del model
        _publish(path, dict(provenance=provenance, languages=languages, digest=e14_lock.digest(languages)))
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'pools', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
