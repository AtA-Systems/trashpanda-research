"""14G G1, CPU validation only. No model fitting or access to either historical panel."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from scripts import (d13_data, e14_lock, e14_mod, e14_refit, e14_state, e14_stream,
                     e14e_diagnostic as surgery, e14e_sweep, e14f_design, e14f_identity,
                     e14g_design as design)
from scripts.e14_lock import digest
from scripts.e14f_identity import require, same
from trashpanda.cognition import tasks
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.training import pad_fields, weight_hash
from trashpanda.provenance.core import parse_json, sha256_file

PLAN = 'c3a73d4d266ee0086d69eac2034931a3426833cb016441f8d0dc5e75b91a732c'
POSITIONS = (0, 1, 2, 16, 17, 18)
PAIRS = 96


def load(inputs, manifest, job):
    key = job['key']
    rec = manifest[key]
    path = inputs/key/'state.pt'
    ident, sha = rec['identity'], rec['sha']
    if key.startswith('14F-'):
        from scripts.e14f_fit import validate_history
        require(ident['manifest_sha'] == '86763008178a232fe13fd10464d0a55d842b4397643c531b18d3b81f41a3dfab',
                'Wrong 14F manifest')
        same(ident['job'], job, 'Job mismatch')
        require(ident['step'] == job['end'], 'Nonterminal input')
        if job['stage'] == 'refit':
            require(ident['parent_sha'] == manifest[job['parent']]['sha'], 'Parent mismatch')
        saved = e14_state._read(path, ident, sha)
        validate_history(job, saved['history'], job['end'])
        require(digest(saved['history']) == rec['history_sha'], 'History mismatch')
        model = e14_mod.build('S', job['seed'], 'cpu', batch_size=64)
        if job['stage'] == 'refit':
            model = model.get_submodule('encoder_'+job['language'])
        e14_state._weights(model, saved['weights'])
        same(e14f_identity.modules(job, model), rec['modules'], 'Module mismatch')
    else:
        e14_lock.check_base(ident['base'])
        same(ident, dict(base=ident['base'], trial=job, step=job['end']), '14D identity')
        if 'role' in job:
            model = e14_refit.load_component(path, ident, sha, 'cpu')
            require(model.parent_sha == manifest[job['parent_key']]['sha'], '14D parent mismatch')
        else:
            model = surgery._parent(inputs, job, rec)
    if 'language' in job:
        tok = d13_data.tokenizer(job['language'])
        require((model.tokenizer.identity, model.tokenizer.ids) == (tok.identity, tok.ids), 'Vocabulary drift')
    return model.eval().requires_grad_(False)


def conditions(fresh, old, gold, slot):
    yield 'refit', fresh
    yield 'incumbent', old
    if slot is not None:
        require(slot in (1, 17), 'Unexpected slot')
        for name, recipient, donor, i, part in (
            ('anchor', fresh, gold, slot, 'values'), ('donor', fresh, old, slot, 'values'),
            ('reverse', old, fresh, slot, 'values'), ('mask', fresh, gold, slot, 'mask'),
            ('neighbor', fresh, gold, slot-1, 'values'), ('opposite', fresh, gold, slot ^ 16, 'values')):
            yield name, surgery._splice(recipient, donor, i, part)


def measure(encoder, rows, lang, target, probe):
    tok = encoder.tokenizer
    tokens = tok.batch([tasks.render(row, lang, 0) for row in rows])
    require(tokens.size(1) <= 32 and not (tokens == tok.UNK).any(), 'Token coverage')
    tokens = F.pad(tokens, (0, 32-tokens.size(1)))
    captured = []
    hook = encoder.pool.register_forward_pre_hook(lambda m, args: captured.append(args)) if probe else None
    try:
        values, logits = encoder(tokens)
    finally:
        if hook:
            hook.remove()
    require(torch.isfinite(values.values).all() and torch.isfinite(logits).all(), 'Nonfinite encoder')
    predicted = Slots(values.values, e14_mod._predicted(values, logits).valid)
    align, mse = e14e_sweep.slot_loss(values.values, target.values, target.valid)
    loss = align + F.binary_cross_entropy_with_logits(logits, target.valid.float())
    counts = target.valid.sum(0)
    local = dict(loss=loss.item(), mse=(mse.sum(0)/counts.clamp_min(1)).tolist(), valid=counts.tolist(),
                 wrong_validity=int(((logits >= 0) != target.valid).sum()), mean_logit=logits.mean(0).tolist())
    if probe:
        (q, k, v), = captured
        weights = encoder.pool(q[:, POSITIONS], k, v, key_padding_mask=tokens == tok.PAD,
                               need_weights=True, average_attn_weights=False)[1]
        local['probe'] = probe_rows(rows, weights, predicted.values, target.values, mse)
    return predicted, local


def probe_rows(rows, attn, values, gold, mse):
    # A/B rows only, two-hop template 0. BOS, graph, from, start, follow, l0, l1, edges.
    require(all(len(row['labels']) == 2 for row in rows), 'Probe requires two-hop graphs')
    metrics = {}
    for q, i in enumerate(POSITIONS):
        a = attn[:, :, q, :]
        span = slice(8+4*i, 11+4*i) if i < 16 else slice(5+i-16, 6+i-16) if i < 18 else None
        labels = [row['edges'][i][1] if i < 16 else row['labels'][i-16] for row in rows] if span else []
        by_label = {}
        for label in tasks.LABELS:
            indices = [j for j, x in enumerate(labels) if x == label]
            by_label[label] = dict(n=len(indices), mse=mse[indices, i].mean().item() if indices else None)
        metrics[str(i)] = dict(entropy=torch.special.entr(a).sum(-1).mean(0).tolist(),
                               mass=a[:, :, span].sum(-1).mean(0).tolist() if span else None, by_label=by_label)
    delta = values[::2, 17]-values[1::2, 17]
    expected = gold[::2, 17]-gold[1::2, 17]
    distance, reference = delta.norm(dim=-1), expected.norm(dim=-1)
    ok = (distance > 0) & (reference > 0)
    metrics['contrast'] = dict(n=len(delta), nonzero=int(ok.sum()), predicted=distance.mean().item(),
                               anchor=reference.mean().item(), zero_predictions=int((distance == 0).sum()),
                               cosine=F.cosine_similarity(delta[ok], expected[ok]).mean().item() if ok.any() else None)
    return metrics


def cell(outputs, gold, dst, arity):
    require(len(outputs) == len(gold) == arity*PAIRS, 'Incomplete audit')
    masks = [0]*arity
    form = exhausted = 0
    for j, ((text, stop), answer) in enumerate(zip(outputs, gold, strict=True)):
        i, position = divmod(j, arity)
        if stop:
            exhausted += position < 2
            continue
        symbol, canonical = d13_data.parse(text, dst)
        masks[position] |= int(symbol == answer) << i
        form += int(canonical and position < 2)
    paired = masks[0] & masks[1]
    result = dict(bits=[f'{m:024x}' for m in masks], paired=f'{paired:024x}', form=form, exhausted=exhausted)
    if arity == 4:
        result['all_four'] = f'{paired & masks[2] & masks[3]:024x}'
    return result


def transitions(cells):
    masks = {k: int(c['paired'], 16) for k,c in cells.items()}
    r, i = masks['refit'], masks['incumbent']
    b = i & ~r
    result = dict(broken=b.bit_count(), fixed=(r & ~i).bit_count())
    if 'anchor' in masks:
        result.update(repaired=(b & masks['anchor']).bit_count(), donor_repaired=(b & masks['donor']).bit_count(),
                      reproduced=(b & ~masks['reverse']).bit_count(), mask_repaired=(b & masks['mask']).bit_count(),
                      neighbor_repaired=(b & masks['neighbor']).bit_count(), new_errors=(r & ~masks['anchor']).bit_count())
    return result


def task(model, fresh, lang, worlds, slot, group):
    arity = 2 if group == 'one' else 4
    require(len(worlds) == PAIRS and all(len(w) == 4 for w in worlds), 'Wrong validation partition')
    # A/B always occupy the first contiguous block, separate from diagnostic edits.
    rows = [x for w in worlds for x in w[:2]]
    if arity == 4:
        rows += [x for w in worlds for x in w[2:]]
    metrics, outputs = {}, {}
    for start in range(0, len(rows), 2*PAIRS):
        batch = rows[start:start+2*PAIRS]
        gold = model.anchor.inputs(pad_fields([tasks.structured_rows(x, 32) for x in batch], 32))
        probe = slot is not None and start == 0 and group in ('early','late')
        current, local = measure(fresh, batch, lang, gold, probe)
        old, incumbent = measure(model.get_submodule('encoder_'+lang), batch, lang, gold, probe)
        if not start:
            metrics = dict(refit=local, incumbent=incumbent)
        cache = []
        for name, slots in conditions(current, old, gold, slot):
            for prior, decoded in cache:
                if torch.equal(prior.valid, slots.valid) and torch.equal(prior.values, slots.values):
                    break
            else:
                decoded = {d: [] for d in e14_mod.LANGS}
                for j in range(0, len(batch), 32):
                    values = Slots(slots.values[j:j+32], slots.valid[j:j+32])
                    for dst, answer in surgery._decode(model, values).items():
                        decoded[dst].extend(answer)
                cache.append((slots, decoded))
            for dst, answer in decoded.items():
                outputs.setdefault(dst, {}).setdefault(name, []).extend(answer)
    order = [2*w+p%2+(p//2)*2*PAIRS for w in range(PAIRS) for p in range(arity)]
    answers = [tasks.execute(rows[j])[0] for j in order]
    cells = {dst: {name: cell([items[j] for j in order], answers, dst, arity) for name, items in variants.items()}
             for dst, variants in outputs.items()}
    return dict(local=metrics, cells=cells, changes={dst: transitions(c) for dst, c in cells.items()})


def route(groups):
    require(set(groups) == set(design.TASKS), 'Missing groups')
    peaks = [max((g['mse'][i] for g in groups.values() if g['valid'][i]), default=0.) for i in range(32)]
    loss = sum(groups[g]['loss'] for g in design.TASKS)/4
    wrong = sum(g['wrong_validity'] for g in groups.values())
    action, target = design.screen(loss, wrong, peaks)
    return dict(loss=loss, wrong=wrong, peaks=peaks, action=action, target=target)


def summarize(groups, slot):
    changes = [groups[g]['changes'][dst] for g in design.TASKS for dst in e14_mod.LANGS]
    v = route({g: row['local']['refit'] for g,row in groups.items()})
    breaks = [c['broken'] for c in changes]
    forms = [row['cells'][dst]['refit']['form'] for row in groups.values() for dst in e14_mod.LANGS]
    summary = dict(validation=v, breaks=breaks, min_form=min(forms),
                   integration=design.integration(breaks) and min(forms) >= 191)
    if slot is not None:
        counts = {k:sum(c[k] for c in changes[2:6]) for k in ('broken','repaired','donor_repaired',
                  'reproduced','mask_repaired','neighbor_repaired','new_errors')}
        summary.update(counts=counts, localization=design.localized(**counts))
    return summary


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, separators=(',',':'))
        f.flush()
        os.fsync(f.fileno())


def run(inputs, pools, out, manifest_sha):
    require(digest(design.plan()) == PLAN and sha256_file(pools) == e14_lock.POOLS, 'Plan or data drift')
    manifest = parse_json((inputs/'manifest.json').read_bytes())
    require(digest(manifest) == manifest_sha, 'Input manifest drift')
    jobs = {j['key']:j for j in e14_lock.jobs()+e14_lock.refits()+e14f_design.design()['jobs']}
    roster = design.roster()
    require(set(manifest) == {row[k] for row in roster for k in ('key','parent')}, 'Input roster')
    for key, row in manifest.items():
        require(sha256_file(inputs/key/'state.pt') == row['sha'], 'Input drift')
    validation = e14_stream.load(pools)['validation']
    data = dict(validation=validation)
    e14f_identity.check_slice(data)
    out.mkdir(mode=0o700)
    write(out/'claim.json', dict(plan=PLAN, inputs=manifest_sha, pools=e14_lock.POOLS, started=time.time()))
    summary = {}
    targets = {k:i for _, a, b, i in design.CASES for k in (a,b)}
    for parent in dict.fromkeys(r['parent'] for r in roster):
        model = load(inputs, manifest, jobs[parent])
        parent_hash = weight_hash(model)
        for r in (row for row in roster if row['parent'] == parent):
            key, lang = r['key'], r['language']
            component = load(inputs, manifest, jobs[key])
            component_hash = weight_hash(component)
            with torch.no_grad():
                local = e14e_sweep.local(component, model.anchor, r, data)
                e14f_identity.gate(local)
                screen = route(local['groups'])
            # Hypothesis slots only for interventions; never pass them to route().
            slot = targets.get(key)
            with torch.inference_mode():
                groups = {g:task(model, component, lang, validation[g][32:], slot, g) for g in design.TASKS}
            require(weight_hash(model) == parent_hash and weight_hash(component) == component_hash, 'Weight drift')
            report = dict(source=r, local=local, screen=screen, groups=groups, slot=slot, parent_sha=parent_hash,
                          anchor_sha=weight_hash(model.anchor), component_sha=component_hash, tokenizer=component.tokenizer.identity)
            write(out/(key+'.json'), report)
            summary[key] = dict(screen=screen, **summarize(groups,slot), digest=digest(report))
            print('Audited', len(summary), 'of 20', flush=True)
    write(out/'results.json',dict(results=summary, finished=time.time(), digest=digest(summary)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','pools','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--manifest-sha', required=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with sdpa_kernel(SDPBackend.MATH):
        run(**vars(parser.parse_args()))
