from collections import defaultdict, deque

import pytest
import torch

from scripts.reasoning.goal_worlds import LIMIT, SIZE, SIZES, worlds


def _moves(x, y):
    return ((min(x + 1, 31), y), (max(x - 1, 0), y),
            (x, min(y + 1, 31)), (x, max(y - 1, 0)), (y, x))


def _distances(goal):
    # Non-loop edges are reversible, so BFS from the goal gives costs to go.
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        state = queue.popleft()
        if distance[state] == 8:
            continue
        for neighbor in _moves(*state):
            if neighbor not in distance:
                distance[neighbor] = distance[state] + 1
                queue.append(neighbor)
    return distance


def test_split_contract():
    assert (SIZE, LIMIT) == (32, 12)
    assert SIZES == {'train': 16384, 'validation': 2048, 'test': 4096}
    seen = set()
    for split, zeros, maximum in [('train', 512, 4), ('validation', 128, 4), ('test', 256, 8)]:
        data = worlds(17, split)
        n = SIZES[split]
        assert set(data) == {'x', 'y', 'group'}
        assert all(t.dtype == torch.long and t.device.type == 'cpu' for t in data.values())
        assert data['x'].shape == (n, 4)
        assert data['y'].shape == data['group'].shape == (n,)
        assert 0 <= data['x'].min() and data['x'].max() < 32
        pairs = set(map(tuple, data['x'].tolist()))
        assert len(pairs) == n and seen.isdisjoint(pairs)
        seen.update(pairs)
        counts = data['group'].bincount().tolist()
        assert len(counts) == maximum + 1 and counts[0] == zeros
        assert max(counts[1:]) - min(counts[1:]) <= 1
        assert data['group'].diff().count_nonzero() > n // 2


def test_next_action_and_depth_against_bfs():
    by_goal = defaultdict(list)
    for split in SIZES:
        data = worlds(17, split)
        for (x, y, gx, gy), action, depth in zip(*(data[k].tolist() for k in ('x', 'y', 'group'))):
            by_goal[gx, gy].append(((x, y), action, depth))
    for goal, cases in by_goal.items():
        distance = _distances(goal)
        for state, action, depth in cases:
            assert depth == distance[state]
            if state == goal:
                assert action == 5
                continue
            moves = _moves(*state)
            # A swap changes no coordinate-sum parity, so a one-swap path
            # cannot tie a direct path. Prefer an optimal swap, then x, then y.
            expected = next(a for a in (4, 0, 1, 2, 3) if distance.get(moves[a]) == depth - 1)
            assert action == expected


def test_seed_order_and_cache_isolation():
    original = {split: worlds(71, split) for split in SIZES}
    worlds(71, 'test')['x'].fill_(-1)
    assert torch.equal(worlds(71, 'test')['x'], original['test']['x'])
    assert not torch.equal(worlds(72, 'test')['x'], original['test']['x'])
    for split in reversed(SIZES):
        regenerated = worlds(71, split)
        assert all(torch.equal(regenerated[k], v) for k, v in original[split].items())
    with pytest.raises(KeyError):
        worlds(71, 'val')
