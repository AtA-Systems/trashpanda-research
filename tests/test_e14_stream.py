from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import random

import pytest
import torch

from scripts import e14_stream as stream


def pools(n=11):
    return {s: {g: [[dict(src=s, group=g, world=i, query=q) for q in 'AB']
                   for i in range(n)] for g in stream.data.TRAIN} for s in ('en', 'es')}


@pytest.mark.parametrize('size', [16, 64])
def test_balanced_pairs_and_epochs(size):
    sampler = stream.Stream(pools(), 14300, size)
    history = defaultdict(list)
    routes = []
    for step in range(88):
        rows, src, dst = sampler.next()
        routes.append((src, dst))
        assert len(rows) == size and sampler.step == step + 1
        batch = defaultdict(set)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a['src'] == src and a['query'] == 'A' and b == dict(a, query='B')
            batch[a['group']].add(a['world'])
            history[src, a['group']].append(a['world'])
        assert {g: len(ids) for g, ids in batch.items()} == dict.fromkeys(stream.data.TRAIN, size // 8)
    for i in range(0, len(routes), 4):
        assert set(routes[i:i+4]) == set(product(('en', 'es'), repeat=2))
    assert len({tuple(routes[i:i+4]) for i in range(0, len(routes), 4)}) > 1
    for worlds in history.values():
        for i in range(0, len(worlds), 11):
            assert sorted(worlds[i:i+11]) == list(range(11))


@pytest.mark.parametrize('size', [16, 64])
def test_weights_only_resume_mid_block(size):
    sampler = stream.Stream(pools(), 67, size)
    for _ in range(7):
        sampler.next()
    state = sampler.state_dict()
    expected = [sampler.next() for _ in range(40)]
    buf = BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    restored = stream.Stream(pools(), 67, size)
    restored.load_state_dict(torch.load(buf, weights_only=True))
    assert restored.step == 7
    assert [restored.next() for _ in expected] == expected
    assert restored.state_dict() == sampler.state_dict()
    with pytest.raises(ValueError):
        stream.Stream(pools(), 68, size).load_state_dict(state)


def test_seed_and_deck_isolation():
    before = random.getstate()
    data = pools()
    arm = stream.Stream(data, 123, 16)
    prefix = [arm.next() for _ in range(30)]
    assert random.getstate() == before
    other = stream.Stream(data, 124, 16)
    assert [other.next() for _ in prefix] != prefix
    replay = stream.Stream(data, 123, 16)
    changed = pools()
    changed['es']['early'] = changed['es']['early'][:3]
    isolated = stream.Stream(changed, 123, 16)
    for expected in prefix:
        assert replay.next() == expected
        rows, src, dst = isolated.next()
        assert (src, dst) == expected[1:]
        def unchanged(batch):
            return [r for r in batch if (src, r['group']) != ('es', 'early')]
        assert unchanged(rows) == unchanged(expected[0])


def test_preparation_seals_test_and_checks_reservation(tmp_path, monkeypatch):
    data = stream.data
    counts = {s: dict.fromkeys(data.TRAIN, 2) for s in data.COUNTS}
    reserve = data.reserve
    report = reserve(set(), set(), counts)
    report['history'] = dict.fromkeys(('scored', 'trained', 'd13'),
                                      {'sha256': sha256(b'[]').hexdigest()})
    support = tmp_path / 'support.json'
    support.write_text(json.dumps(report))
    monkeypatch.setattr(stream, 'SUPPORT', support)
    monkeypatch.setattr(data, 'history', lambda: (set(), set(), set()))
    monkeypatch.setattr(data, 'reserve', lambda *a, **kw: reserve(*a, counts, **kw))
    path = tmp_path / 'pools.gz'
    stream.prepare(path)
    result = stream.load(path)
    assert set(result) == {'en', 'es', 'validation'}
    for split, groups in result.items():
        for worlds in groups.values():
            assert len(worlds) == 2
            assert all(len(w) == (4 if split == 'validation' else 2) for w in worlds)
    report['pools']['test']['one']['sha256'] = 'wrong'
    support.write_text(json.dumps(report))
    path.unlink()
    with pytest.raises(ValueError, match='Reservation'):
        stream.prepare(path)
    assert not path.exists()
