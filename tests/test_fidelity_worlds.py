from collections import Counter, defaultdict
from hashlib import sha256
import json

import pytest

from scripts.fidelity import preflight, worlds
from trashpanda.cognition import tasks


def test_fixture_matches_locked_splits_and_excludes_all_m1_worlds():
    seen, vocab = worlds.reference()
    splits = worlds.generate()
    plan = json.loads(preflight.CANDIDATE.read_bytes())
    assert preflight.manifest(splits) == plan
    for split, rows in splits.items():
        assert sha256(worlds.payload(rows)).hexdigest() == plan['splits'][split]['sha256']
        assert rows == sorted(rows, key=worlds.cell)
        pairs = defaultdict(list)
        cells = Counter()
        for row in rows:
            assert row['split'] == split
            task = tasks.parse(row['text']['en'], 'en')
            assert tasks.parse(row['text']['es'], 'es') == task
            assert row['answer'] == tasks.execute(task)[0]
            assert row['fields'] == [list(f) for f in tasks.structured_rows(task, 32)]
            assert row['depth'] == len(row['fields'])
            assert row['world'] == worlds.world_id(task)
            for lang, sentence in row['text'].items():
                assert not set(sentence.split()) - vocab[lang]
            pairs[row['world']].append(row)
            cells[worlds.cell(row), row['answer']] += 1
        assert seen.isdisjoint(pairs)
        seen.update(pairs)
        for a, b in pairs.values():
            assert (a['template'], b['template']) == (0, 1)
            assert a['fields'] == b['fields'] and a['answer'] == b['answer']
            assert all(a['text'][lang] != b['text'][lang] for lang in ('en', 'es'))
        assert len(cells) == 6 * 3 * 2 * 8
        for (cell, answer), n in cells.items():
            family, op, depth, template = cell
            assert depth in range(2, 8) and template in (0, 1)
            assert op in (('follow',) if family == 'graph' else ('set', 'copy'))
            assert answer in (tasks.ENTITIES if family == 'graph' else tasks.VALUES)
            assert n == (4 if split == 'validation' else 32) // (1 if family == 'graph' else 2)


def test_world_identity_is_not_a_rendering_or_query_id():
    graph = dict(family='graph', edges=[['e1', 'l0', 'e2'], ['e2', 'l1', 'e0']], start='e1')
    assert worlds.world_id(graph) == worlds.world_id(dict(graph, start='e2', edges=graph['edges'][::-1]))
    steps = dict(family='variables', instructions=[['set', 'e1', 'v0'], ['copy', 'e0', 'e1']], target='e0')
    assert worlds.world_id(steps) == worlds.world_id(dict(steps, target='e1'))
    assert worlds.world_id(steps) != worlds.world_id(dict(steps, instructions=steps['instructions'][::-1]))
    assert worlds.operation(steps) == 'copy'
    assert worlds.operation(dict(steps, instructions=steps['instructions'] + [['set', 'e0', 'v1']])) == 'set'
    with pytest.raises(ValueError, match='coverage'):
        list(worlds.variants(steps, 2, 'test', {'en': set(), 'es': set()}))
