"""Frozen M1 field probes and matched slot interventions for COG-EXP-012B."""
from itertools import groupby
import time

import torch

from trashpanda.cognition import artifacts
from trashpanda.cognition.interfaces import Context, Slots
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.training import pad_fields, weight_hash
from scripts.fidelity.controls import reference_mask
from scripts.fidelity.study import BATCH

SOURCES = ('anchor', 'en', 'es')
PATHS = ('anchor', 'natural', 'matched', 'early', 'late', 'wrong_early', 'wrong_late')


def load_cpu(directory, expected):
    # Use the pinned artifact checks; remap only the device, never the saved file.
    verified, meta = artifacts._verified(directory, artifacts.CHECKPOINT)
    if (verified.artifact_id != expected['checkpoint_id'] or meta['stage'] is not None
            or meta['config']['seed'] != expected['seed']):
        raise ValueError('Wrong seed or checkpoint boundary')
    config = dict(meta['config'], device='cpu')
    system, _ = artifacts._system(directory, dict(meta, config=config))
    system.requires_grad_(False).eval()
    if weight_hash(system) != expected['weights']:
        raise ValueError('CPU weight identity differs from Experiment 12')
    return system


def splice(x, reference, early, wrong):
    # Split the actual valid slots, not the padded 32-slot capacity.
    valid = reference.valid
    if not torch.equal(valid, x.valid):
        raise ValueError('Interventions require the common reference mask')
    prefix = torch.arange(valid.size(1), device=valid.device) < valid.sum(1, keepdim=True) // 2
    donor = reference.values.roll(-1, 0) if wrong else reference.values
    use = (prefix if early else ~prefix) & valid
    return Slots(torch.where(use[..., None], donor, x.values), valid)


def probe(system, x):
    logits = system.anchor.recover(x)
    if not torch.isfinite(logits).all():
        raise ValueError('Invalid field readout')
    return [pred[valid].tolist() for pred, valid in zip(logits.argmax(-1), x.valid, strict=True)]


def decode(system, contexts, slots):
    result = unroll(system.core, system.config, slots, contexts, fixed_depth=8, memory=None)
    if any(e.status != 'finished' or e.iterations != 8 or e.reads for e in result.episodes):
        raise ValueError('Unexpected execution')
    return [None if d.exhausted else d.text for d in system.decoder_en.decode(result.answer)]


@torch.no_grad()
def measure(system, rows, deadline):
    from scripts.slot_worlds import cell
    if system.training or not rows or rows != sorted(rows, key=cell):
        raise ValueError('Expected an ordered diagnostic on a frozen system')
    start = time.monotonic()
    before = weight_hash(system)
    batches = []
    for _, group in groupby(rows, key=cell):
        items = list(group)
        for offset in range(0, len(items), BATCH):
            batch = items[offset:offset+BATCH]
            if len(batch) != BATCH or len({r['world'] for r in batch}) != BATCH:
                raise ValueError('Need a full batch of distinct worlds')
            fields = pad_fields([r['fields'] for r in batch], system.config.wire.input_slots)
            ref = system.anchor.inputs(fields)
            contexts = [Context(r['world'], r['world'], 1) for r in batch]
            batches.append((batch, contexts, ref))

    # Complete the reference calibration before any learned probe or intervention.
    calibration = []
    for batch, _, ref in batches:
        if time.monotonic() >= deadline:
            raise TimeoutError
        calibration.extend(probe(system, ref))
    reference_exact = sum(pred == r['fields'] for pred, r in zip(calibration, rows, strict=True))
    print('reference exact', reference_exact, '/', len(rows), flush=True)
    results = []
    for batch, contexts, ref in batches:
        if time.monotonic() >= deadline:
            raise TimeoutError
        reads = {'anchor': calibration[len(results):len(results)+BATCH]}
        inputs = {'anchor': ref}
        for lang in ('en', 'es'):
            encoder = getattr(system, 'encoder_' + lang)
            text = [r['text'][lang] for r in batch]
            x = reference_mask(encoder, text, ref.valid)
            reads[lang] = probe(system, x)
            if lang == 'en':
                inputs.update(natural=encoder.encode(text), matched=x)
                for name in ('early', 'late'):
                    inputs[name] = splice(x, ref, name == 'early', False)
                    inputs['wrong_' + name] = splice(x, ref, name == 'early', True)
        predictions = {k: decode(system, contexts, inputs[k]) for k in PATHS}
        for i, r in enumerate(batch):
            results.append(dict(world=r['world'], group=r['group'], template=r['template'],
                                donor=batch[(i+1) % BATCH]['world'],
                                fields={k: v[i] for k, v in reads.items()},
                                answers={k: v[i] for k, v in predictions.items()}))
    if weight_hash(system) != before or time.monotonic() >= deadline:
        raise ValueError('Model changed or deadline expired')
    return dict(seed=system.config.seed, weights=before, seconds=time.monotonic()-start, rows=results)
