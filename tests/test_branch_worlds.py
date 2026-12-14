"""Replay branch programs using only their public encoding and private table."""
import random
from collections import Counter

import torch

from scripts.reasoning.branch_worlds import SIZES, worlds


def _replay(instruction, table, answer, depth, expert):
    rows = [instruction[i:i+4] for i in range(1, 41, 4)]
    assert sum(a == b for a, b, _, _ in rows) == 2
    assert all(op in (0, 1, 2) for _, _, op, _ in rows)
    current = instruction[0]
    visited, external, thinks = set(), '', 0
    for i, step in enumerate(expert):
        assert current not in visited
        visited.add(current)
        a, b, op, r = rows[current]
        if a == b:
            assert current == answer
            assert step == [3, current, -100]
            assert expert[i+1:] == [[-1, -1, -1]] * (8 - i)
            assert len(external) == depth
            assert thinks <= int(0 < depth <= 7)
            return '111' in external, thinks
        assert step == [op, current, r if op == 0 else -100]
        if op == 2:
            current = 9 - current
            thinks += 1
        else:
            external += str(op)
            current = table[current] if op == 1 else (current + r) % 10
    raise AssertionError('missing FINISH')


def test_replay_and_split_constraints():
    assert SIZES == {'train': 16384, 'validation': 2048, 'test': 4096}
    seen = set()
    for split, n in SIZES.items():
        data = worlds(17, split)
        shapes = {'instruction': (n, 41), 'tokens': (n, 41), 'table': (n, 10),
                  'y': (n,), 'group': (n,), 'expert': (n, 9, 3)}
        assert data.keys() == shapes.keys()
        for name, tensor in data.items():
            assert tensor.shape == shapes[name]
            assert tensor.dtype == torch.long and tensor.device.type == 'cpu'
        digits = data['instruction']
        assert digits.min() == 0 and digits.max() == 9
        assert (data['tokens'] - digits).unique().tolist() == [0, 10]
        assert torch.equal(data['table'].sort().values, torch.arange(10).expand(n, 10))
        counts, triples, thinks = Counter(), Counter(), Counter()
        columns = ('instruction', 'table', 'y', 'group', 'expert')
        for case in zip(*(data[key].tolist() for key in columns)):
            table, depth = tuple(case[1]), case[3]
            assert table not in seen
            seen.add(table)
            triple, think = _replay(*case)
            counts[depth] += 1
            triples[depth] += triple
            thinks[depth] += think
        assert set(counts) == set(range(9 if split == 'test' else 5))
        assert max(counts.values()) - min(counts.values()) <= 1
        for depth, count in counts.items():
            if split == 'test' and depth >= 3:
                assert abs(2 * triples[depth] - count) <= 1
            else:
                assert not triples[depth]
            if 0 < depth <= 7:
                assert abs(2 * thinks[depth] - count) <= 2


def test_determinism_and_rng_isolation():
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    first = worlds(17, 'test')
    assert not torch.equal(first['table'], worlds(18, 'test')['table'])
    worlds(17, 'validation')
    second = worlds(17, 'test')
    for key in first:
        assert torch.equal(first[key], second[key])
    second['table'].zero_()
    assert torch.equal(first['table'], worlds(17, 'test')['table'])
    assert python_state == random.getstate()
    assert torch.equal(torch_state, torch.get_rng_state())
