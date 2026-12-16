"""14A validation and shared cell arithmetic. Bit i denotes world i (LSB first)."""
import math
from statistics import mean

import torch

from scripts import d13_data, e14_lm, e14_mod, e14_validation
from scripts.e14_profile import ROUTES
from trashpanda.cognition import tasks


GROUPS = d13_data.GROUPS
WORLDS = 128
QUESTIONS = ('a', 'b', 'relevant', 'irrelevant')


def _loss(model, validation):
    # Same balanced A/B fixture in each direction; edits are generation-only.
    lm = model.arm in ('M', 'M+')
    size = model.batch_size if lm else model.config.batch
    loss = e14_lm.loss if lm else e14_mod.loss
    batch = [row for i in range(size // 8) for group in GROUPS
             for row in validation[group][i][:2]]
    value = mean(loss(model, model.arm, batch, *route).item() for route in ROUTES)
    if not math.isfinite(value):
        raise ValueError('Nonfinite validation loss')
    return value


def _cell(outputs, answers, dst, *, terminal=False):
    masks = dict.fromkeys(QUESTIONS, 0)
    form, exhausted = masks.copy(), masks.copy()
    for j, ((text, done), gold) in enumerate(zip(outputs, answers, strict=True)):
        question, bit = QUESTIONS[j % 4], 1 << (j // 4)
        if done:
            exhausted[question] |= bit
            continue
        symbol, canonical = d13_data.parse(text, dst)
        if canonical:
            form[question] |= bit
        if symbol == gold:
            masks[question] |= bit
    masks['paired'] = masks['a'] & masks['b']
    masks['all_four'] = masks['paired'] & masks['relevant'] & masks['irrelevant']

    def bits(values):
        width = 64 if terminal else 32
        return {key: f'{mask:0{width}x}' for key, mask in values.items()}

    counts = {key: mask.bit_count() for key, mask in masks.items()}
    counts.update(a_relevant=(masks['a'] & masks['relevant']).bit_count(),
                  a_irrelevant=(masks['a'] & masks['irrelevant']).bit_count(),
                  form=sum(map(int.bit_count, form.values())),
                  exhausted=sum(map(int.bit_count, exhausted.values())), bits=bits(masks))
    if terminal:
        counts.update(form_bits=bits(form), exhausted_bits=bits(exhausted))
    return counts


@torch.no_grad()
def evaluate(model, validation, *, parity=False):
    """Score 128 quartets per task. Form and exhaustion count individual outputs."""
    if set(validation) != set(GROUPS) or any(
            len(worlds) != WORLDS or any(len(q) != 4 for q in worlds)
            for worlds in validation.values()):
        raise ValueError('Expected 128 validation quartets per task')
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        value = _loss(model, validation)
        if model.arm == 'prefix':
            return dict(loss=value, paired=None, all_four=None, cells={})

        rows = [row for group in GROUPS for quartet in validation[group] for row in quartet]
        outputs = e14_validation.generate(model, rows, 512, optimized=True)
        if parity and outputs != e14_validation.generate(model, rows, 512, optimized=False):
            raise AssertionError('Validation generation parity failure')
        if tuple(outputs) != ROUTES or any(len(v) != len(rows) for v in outputs.values()):
            raise ValueError('Incomplete validation generation')
        answers = [tasks.execute(row)[0] for row in rows]
        cells = {}
        totals = dict(paired=0, all_four=0)
        for i, group in enumerate(GROUPS):
            section = slice(i * WORLDS * 4, (i + 1) * WORLDS * 4)
            cells[group] = {}
            for src, dst in ROUTES:
                cell = _cell(outputs[src, dst][section], answers[section], dst)
                cells[group][f'{src}-{dst}'] = cell
                if group in ('early', 'late'):
                    for metric in totals:
                        totals[metric] += cell[metric]
        return dict(loss=value, cells=cells, **totals)
    finally:
        for module, training in modes:
            module.training = training
