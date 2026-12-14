"""Deterministic, loop-free branch programs for Experiment 10B."""
import random
from functools import lru_cache
from itertools import product

import torch

SIZES = {'train': 16384, 'validation': 2048, 'test': 4096}
_ADD, _LOOKUP, _THINK, _FINISH = range(4)
_DIGITS = range(10)


@lru_cache(None)
def _patterns(depth, triple):
    # Classify before inserting THINK: only external calls count toward a run.
    run = (_LOOKUP,) * 3
    return [ops for ops in product((_ADD, _LOOKUP), repeat=depth)
            if any(ops[i:i+3] == run for i in range(depth - 2)) == triple]


def _path_and_table(rng, ops, seen):
    while True:
        # Reserve the complementary pair first so THINK can never revisit a state.
        digits = list(_DIGITS)
        if _THINK in ops:
            i = ops.index(_THINK)
            current = rng.randrange(10)
            digits.remove(current)
            digits.remove(9 - current)
            path = rng.sample(digits, len(ops) - 1)
            path[i:i] = [current, 9 - current]
        else:
            path = rng.sample(digits, len(ops) + 1)

        fixed = {src: dst for src, dst, op in zip(path, path[1:], ops) if op == _LOOKUP}
        free = [d for d in _DIGITS if d not in fixed.values()]
        rng.shuffle(free)
        table = tuple(fixed[d] if d in fixed else free.pop() for d in _DIGITS)
        if table not in seen:
            seen.add(table)
            return path, table
        # Resample the path too: a long lookup chain may leave few completions.


def _case(rng, depth, triple, think, seen):
    ops = list(rng.choice(_patterns(depth, triple)))
    if think:
        ops.insert(rng.randrange(depth + 1), _THINK)
    path, table = _path_and_table(rng, ops, seen)
    extra_stop = rng.choice([d for d in _DIGITS if d not in path])
    instruction = [path[0]]
    for digit in _DIGITS:
        a = rng.randrange(10)
        b = a if digit in (path[-1], extra_stop) else (a + rng.randrange(1, 10)) % 10
        # Equality alone signals FINISH; even stop rows have ordinary op fields.
        instruction.extend((a, b, rng.randrange(3), rng.randrange(10)))

    expert = []
    for current, dest, op in zip(path, path[1:], ops):
        index = 1 + 4 * current + 2
        instruction[index] = op
        right = -100
        if op == _ADD:
            right = instruction[index + 1] = (dest - current) % 10
        expert.append((op, current, right))
    expert.append((_FINISH, path[-1], -100))
    expert.extend([(-1, -1, -1)] * (9 - len(expert)))
    tokens = [digit + 10 * rng.getrandbits(1) for digit in instruction]
    return instruction, tokens, table, path[-1], depth, expert


@lru_cache(maxsize=1)
def _splits(seed):
    # A fixed generation order makes collision handling independent of caller order.
    rng = random.Random(seed)
    seen, result = set(), {}
    keys = ('instruction', 'tokens', 'table', 'y', 'group', 'expert')
    for split, size in SIZES.items():
        groups = 9 if split == 'test' else 5
        plans = []
        for i in range(size):
            ordinal, depth = divmod(i, groups)
            mixed = split == 'test' and depth >= 3
            # Alternate which pattern gets the extra case at odd group sizes.
            triple = mixed and ordinal % 2 == depth % 2
            think = 0 < depth <= 7 and (ordinal // 2 if mixed else ordinal) % 2 == 0
            plans.append((depth, triple, think))
        rng.shuffle(plans)
        cases = [_case(rng, *plan, seen) for plan in plans]
        result[split] = {key: torch.tensor(column, dtype=torch.long, device='cpu')
                         for key, column in zip(keys, zip(*cases))}
    return result


def worlds(seed: int, split: str) -> dict[str, torch.Tensor]:
    """Return an independent CPU copy of a split, with private tables unique per seed."""
    if split not in SIZES:
        raise KeyError(split)
    return {key: value.clone() for key, value in _splits(seed)[split].items()}
