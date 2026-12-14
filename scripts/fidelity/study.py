"""Paired experiment mechanics. No optimizer, model selection or checkpoint writes."""
from itertools import groupby
from math import isfinite
from time import monotonic

from trashpanda.cognition.training import weight_hash
from .controls import evaluate_batch
from .worlds import cell

BATCH = 16


def measure(system, rows, deadline):
    """Keep shuffle partners in one stratum, and bind each prediction to its world."""
    if not rows or len({r['split'] for r in rows}) != 1 or rows != sorted(rows, key=cell):
        raise ValueError('Expected one complete ordered split')
    if not isfinite(deadline):
        raise ValueError('Expected a finite deadline')
    before = weight_hash(system)
    start = monotonic()
    predictions = []
    system.eval()
    for _, group in groupby(rows, key=cell):
        items = list(group)
        for offset in range(0, len(items), BATCH):
            if monotonic() >= deadline:
                raise TimeoutError('No further batches permitted')
            batch = items[offset:offset + BATCH]
            outputs = evaluate_batch(system, batch)
            for i, (row, output) in enumerate(zip(batch, outputs, strict=True)):
                predictions.append(dict(world=row['world'], template=row['template'],
                                        donor=batch[(i + 1) % len(batch)]['world'], paths=output))
    if before != weight_hash(system):
        raise ValueError('Model changed during evaluation')
    if monotonic() >= deadline:
        raise TimeoutError('Evaluation exceeded deadline')
    return dict(seed=system.config.seed, weights=before, seconds=monotonic() - start, predictions=predictions)
