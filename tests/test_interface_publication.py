"""Replay COG-EXP-012 from released predictions without private checkpoints."""
from itertools import groupby

import pytest

from scripts.fidelity import preflight, stats, study, worlds
from scripts.run_fidelity import PLAN, digest
from trashpanda.provenance.core import parse_json


def test_fidelity_publication():
    folder = PLAN.parent
    receipt = parse_json((folder / 'complete.json').read_bytes())
    assert receipt['plan'] == digest(PLAN)
    assert set(receipt['files']) == {f'{split}-{suffix}.json'
                                     for split in ('validation', 'test')
                                     for suffix in ('0', '1', '2', 'summary')}
    for name, sha in receipt['files'].items():
        assert digest(folder / name) == sha, name

    splits = worlds.generate()
    assert preflight.manifest(splits) == parse_json(preflight.CANDIDATE.read_bytes())
    weights = {}
    for split, rows in splits.items():
        donors = []
        for _, group in groupby(rows, key=worlds.cell):
            ids = [r['world'] for r in group]
            for start in range(0, len(ids), study.BATCH):
                batch = ids[start:start + study.BATCH]
                donors.extend(batch[1:] + batch[:1])
        runs = []
        for seed in range(3):
            run = parse_json((folder / f'{split}-{seed}.json').read_bytes())
            assert run['seed'] == seed and run['seconds'] > 0
            assert weights.setdefault(seed, run['weights']) == run['weights']
            assert [p['donor'] for p in run['predictions']] == donors
            runs.append(run)
        assert len(set(weights.values())) == 3
        actual = stats.summarize(rows, runs)
        saved = parse_json((folder / f'{split}-summary.json').read_bytes())
        assert actual['cells'] == saved['cells']
        assert actual['tasks'].keys() == saved['tasks'].keys() == {'graph', 'variables'}
        for task, result in actual['tasks'].items():
            expected = saved['tasks'][task]
            estimates = [(result[k], expected[k]) for k in ('primary', 'interaction')]
            estimates.extend(zip(result['seeds'], expected['seeds'], strict=True))
            for a, b in estimates:
                # Python 3.12 changed float summation; allow only rounding error.
                for key in ('n', 'clusters', 'method'):
                    assert a[key] == b[key]
                for key in ('value', 'se', 'ci'):
                    assert a[key] == pytest.approx(b[key], abs=1e-12, rel=0)
