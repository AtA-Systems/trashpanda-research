"""14F v2 component identities and pre-integration local certificates."""
import math
import re

from scripts import d13_data, e14_mod, e14e_plan
from scripts.e14_lock import digest
from trashpanda.cognition.training import weight_hash

SLICE = '0f6f70c053f29ac816ab49fdb0c990391968e2b3e7e217378e237b4ec8d05cef'
ROWS = {'one': 2, 'early': 6, 'late': 6, 'variables': 3}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(value):
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'Invalid SHA-256')
    return value


def same(actual, expected, label):
    # Strict type equality for JSON numbers, flags, ordered lists and key sets.
    require(digest(actual) == digest(expected), label)


def check_slice(pools):
    rows = {g: [q[:2] for q in worlds[:32]] for g, worlds in pools['validation'].items()}
    require(digest(rows) == SLICE, 'Changed validation slice')


def vocab(name):
    return e14_mod._reference_vocab() if name == 'original' else d13_data.tokenizer(name[-2:])


def module_names(job):
    if job['stage'] == 'prefix':
        return ['core', 'anchor', 'original']
    require(job['stage'] == 'S', 'Not a complete system')
    return ['core', 'anchor'] + [f'{role}-incumbent-{lang}' for role in ('encoder', 'decoder')
                                 for lang in ('en', 'es')]


def check_modules(job, hashes):
    if job['stage'] == 'refit':
        expected = dict(component_sha=sha(hashes['component_sha']), tokenizer_sha=vocab(job['language']).identity)
    else:
        expected = {}
        for name in module_names(job):
            expected[name] = sha(hashes[name])
            if name not in ('core', 'anchor'):
                expected[name+'-tokenizer'] = vocab(name).identity
    same(hashes, expected, 'Module or tokenizer map mismatch')


def modules(job, model):
    def token(part, name):
        actual, expected = part.tokenizer, vocab(name)
        require((actual.words, actual.ids, actual.identity) == (expected.words, expected.ids, expected.identity),
                'Changed tokenizer')
        return actual.identity

    if job['stage'] == 'refit':
        return dict(component_sha=weight_hash(model), tokenizer_sha=token(model, job['language']))
    require(model.arm == job['stage'] and model.anchor.arm == 'separate', 'Wrong model or layout')
    result = {}
    for name in module_names(job):
        attr = 'reference' if name == 'original' else name.replace('-incumbent-', '_')
        part = model.get_submodule(attr)
        result[name] = weight_hash(part)
        if name not in ('core', 'anchor'):
            result[name+'-tokenizer'] = token(part, name)
    return result


def gate(local):
    """Reconstruct all four aggregates in the exact 14E reduction order."""
    groups = local['groups']
    require(set(groups) == set(ROWS), 'Incomplete certificate groups')

    def scalar(x):
        return type(x) in (float, int) and math.isfinite(x) and x >= 0

    for task, length in ROWS.items():
        record = groups[task]
        require(set(record) == {'loss', 'mse', 'valid', 'wrong_validity'}, 'Malformed certificate group')
        valid = [64]*length + [0]*(16-length)
        same(record['valid'], valid*2, 'Unexpected fact/query validity counts')
        values = record['mse']
        # Both banks have one valid slot per structured row, including padded path labels.
        require(isinstance(values, list) and len(values) == 32 and scalar(record['loss']) and
                all(scalar(v) and (n or v == 0) for v, n in zip(values, valid*2, strict=True)) and
                type(record['wrong_validity']) is int and 0 <= record['wrong_validity'] <= 64*32,
                'Invalid slot measurements')
    summary = dict(groups=groups, loss=sum(groups[g]['loss'] for g in ROWS)/4,
                   max_slot_mse=max(max(r['mse']) for r in groups.values()),
                   wrong_validity=sum(r['wrong_validity'] for r in groups.values()))
    summary['certified'] = e14e_plan.certified(summary)
    same(local, summary, 'Stale or altered gate')
    return summary['certified']


def binding(job, manifest_sha, checkpoint_sha, parent_sha, anchor_sha, hashes):
    check_modules(job, hashes)
    return dict(job=job['key'], parent=job['parent'], manifest_sha=sha(manifest_sha),
                validation_slice_sha=SLICE, checkpoint_sha=sha(checkpoint_sha),
                parent_sha=sha(parent_sha), anchor_sha=sha(anchor_sha), **hashes)


def certificate(job, manifest_sha, checkpoint_sha, parent_sha, component, anchor, pools):
    from scripts.e14e_sweep import local
    require(job['stage'] == 'refit' and job['role'] == 'encoder' and not any(
        p.requires_grad for p in anchor.parameters()), 'Certificate requires an encoder and frozen Anchor')
    check_slice(pools)
    hashes, anchor_sha = modules(job, component), weight_hash(anchor)
    modes = {m: m.training for root in (component, anchor) for m in root.modules()}
    try:
        measurements = local(component.eval(), anchor.eval(), job, pools)
        gate(measurements)
    finally:
        for mod, mode in modes.items():
            mod.training = mode
        require(modules(job, component) == hashes and weight_hash(anchor) == anchor_sha,
                'Certificate changed a partner')
    return dict(**binding(job, manifest_sha, checkpoint_sha, parent_sha, anchor_sha, hashes),
                local=measurements)
