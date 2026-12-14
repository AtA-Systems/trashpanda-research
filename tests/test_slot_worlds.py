from collections import Counter, defaultdict
from itertools import groupby

from scripts import slot_worlds, run_slots
from scripts.fidelity import worlds
from trashpanda.cognition import tasks
from trashpanda.provenance.core import parse_json


def test_fresh_balanced_and_paired():
    rows = slot_worlds.generate()
    assert len(rows) == 1152
    assert run_slots.manifest(rows) == parse_json(run_slots.PLAN.read_bytes())
    seen, _ = worlds.reference()
    seen.update(r['world'] for split in worlds.generate().values() for r in split)
    pairs = defaultdict(list)
    for (group, depth, template), batch in groupby(rows, key=slot_worlds.cell):
        batch = list(batch)
        assert len(batch) == len({r['world'] for r in batch}) == 32
        assert set(Counter(r['answer'] for r in batch).values()) == {4}
        for row in batch:
            task = tasks.parse(row['text']['en'], 'en')
            assert task == tasks.parse(row['text']['es'], 'es')
            assert tasks.execute(task)[0] == row['answer']
            assert len(row['fields']) == depth + int(group in ('converge', 'fork_a', 'fork_b'))
            if group in ('set', 'copy'):
                assert worlds.operation(task) == group
            else:
                sinks = {e[2] for e in task['edges']} - {e[0] for e in task['edges']}
                assert len(sinks) == (2 if group.startswith('fork') else 1)
            pairs[row['world']].append(row)
    assert seen.isdisjoint(pairs) and len(pairs) == 480
    assert Counter(map(len, pairs.values())) == {2: 384, 4: 96}
    for variants in pairs.values():
        assert {r['template'] for r in variants} == {0, 1}
        if len(variants) == 4:
            for t in (0, 1):
                a, b = [r for r in variants if r['template'] == t]
                assert a['answer'] != b['answer']
                for lang in ('en', 'es'):
                    assert sum(x != y for x, y in zip(a['text'][lang].split(), b['text'][lang].split(), strict=True)) == 1
