"""Deterministic grid goals stratified by optimal tool calls before FINISH."""
import random
from functools import lru_cache
from itertools import product

import torch

SIZE = 32
LIMIT = 12
SIZES = {'train': 16384, 'validation': 2048, 'test': 4096}
_ZERO = {'train': 512, 'validation': 128, 'test': 256}
_MAX_DEPTH = {'train': 4, 'validation': 4, 'test': 8}


@lru_cache(maxsize=1)
def _buckets():
    # Enumerate once across seeds. A swap can commute past a move by changing
    # its axis, and two adjacent swaps cancel, so only two routes matter.
    buckets = [[] for _ in range(max(_MAX_DEPTH.values()) + 1)]
    for x, y, gx, gy in product(range(SIZE), repeat=4):
        direct = abs(x - gx) + abs(y - gy)
        swapped = 1 + abs(y - gx) + abs(x - gy)
        depth = min(direct, swapped)
        if depth >= len(buckets):
            continue
        if swapped < direct:
            action = 4
        elif x != gx:
            action = 0 if x < gx else 1
        elif y != gy:
            action = 2 if y < gy else 3
        else:
            action = 5
        buckets[depth].append(((x, y, gx, gy), action, depth))
    return buckets


@lru_cache(maxsize=1)
def _splits(seed):
    rng = random.Random(seed)
    rows = {split: [] for split in SIZES}
    for depth, bucket in enumerate(_buckets()):
        counts = {}
        for split, size in SIZES.items():
            if depth <= _MAX_DEPTH[split]:
                base, extra = divmod(size - _ZERO[split], _MAX_DEPTH[split])
                counts[split] = _ZERO[split] if depth == 0 else base + (depth <= extra)
        # Draw once per depth so splits are disjoint regardless of request order.
        sample = rng.sample(bucket, sum(counts.values()))
        start = 0
        for split, count in counts.items():
            rows[split].extend(sample[start:start + count])
            start += count

    result = {}
    for split, cases in rows.items():
        rng.shuffle(cases)
        result[split] = {key: torch.tensor(column, dtype=torch.long, device='cpu')
                         for key, column in zip(('x', 'y', 'group'), zip(*cases))}
    return result


def worlds(seed: int, split: str) -> dict[str, torch.Tensor]:
    """Return independent CPU tensors for states, canonical next actions and depths."""
    if split not in SIZES:
        raise KeyError(split)
    return {key: value.clone() for key, value in _splits(seed)[split].items()}
