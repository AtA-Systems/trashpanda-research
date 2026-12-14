import hashlib
import json
import subprocess
import sys

import pytest

from scripts.reasoning.stats import summarize


@pytest.fixture
def raw():
    runs = []
    for seed in (2, 0, 1):
        size = 2**seed
        gains = int(seed != 2)
        runs.append(dict(
            seed=seed, labels=[9] * 4096, steps=200,
            groups=[0] * size + [1] + [2] * (4095 - size),
            predictions={
                'base': [0] * gains + [9] * (4096 - gains),
                'trial': [9] * gains + [0] * (size - gains) + [9] * (4096 - size),
            },
        ))
    return dict(study='logic', plan='v1', reference='base', num_classes=10,
                groups=['rare', 'single', 'common'], seeds=runs)


def test_paired_counts_and_equal_seed_weight(raw):
    report = summarize(raw)
    strata = report['strata']
    assert set(strata) == {'all', 'rare', 'single', 'common'}
    for group in strata.values():
        assert set(group) == {'base', 'trial'}
        assert group['base']['paired_ci_pp'] == [0, 0]
        assert group['base']['delta_pp'] == 0
    rare = strata['rare']['trial']
    assert rare == dict(n=7, errors=5, harmful_cases=5, beneficial_cases=2,
                        seed_accuracy_pct=[100, 50, 0], accuracy_pct=50, delta_pp=0,
                        paired_ci_pp=pytest.approx([-100 / 3, 100 / 3]))
    assert strata['single']['trial']['n'] == 3
    assert strata['common']['trial']['n'] == 3 * 4096 - 10
    overall = strata['all']['trial']
    assert overall['n'] == 3 * 4096
    assert overall['delta_pp'] == pytest.approx(-100 / 4096)
    assert overall['accuracy_pct'] == pytest.approx(100 * (1 - 5 / (3 * 4096)))


def test_cli_and_raw_identity(raw, tmp_path):
    source = tmp_path / 'raw.json'
    output = tmp_path / 'nested' / 'summary.json'
    source.write_text(json.dumps(raw))
    subprocess.run([sys.executable, '-m', 'scripts.reasoning.stats', '--raw', source,
                    '--output', output], check=True)
    report = json.loads(output.read_text())
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()
    assert report == dict(study='logic', plan='v1', reference='base',
                          raw_identity=hashlib.sha256(encoded).hexdigest(),
                          strata=summarize(raw)['strata'])
    raw['seeds'][0]['steps'] += 100
    assert summarize(raw)['raw_identity'] != report['raw_identity']


@pytest.mark.parametrize('field,value', [
    ('study', ' '), ('plan', None), ('reference', 'missing'), ('num_classes', 10.0),
    ('num_classes', 9), ('groups', []), ('groups', ['a', 'a', 'b']),
    ('groups', ['all', 'b', 'c']), ('groups', ['a', '', 'c']), ('groups', 'abc'),
    ('seeds', None),
])
def test_invalid_metadata(raw, field, value):
    raw[field] = value
    with pytest.raises(ValueError):
        summarize(raw)


@pytest.mark.parametrize('field,value', [
    ('seed', 1), ('seed', 97), ('seed', 2.0), ('labels', None), ('labels', [0] * 4095),
    ('groups', [0] * 4096), ('groups', None), ('predictions', {}),
    ('predictions', {'base': [0] * 4096}), ('predictions', {'trial': [0] * 4096}),
    ('predictions', {'base': [0] * 4096, 'trial': [0] * 4097}),
])
def test_invalid_run(raw, field, value):
    raw['seeds'][0][field] = value
    with pytest.raises(ValueError):
        summarize(raw)


@pytest.mark.parametrize('field,limit', [('labels', 10), ('groups', 3), ('trial', 10)])
@pytest.mark.parametrize('bad', [False, 1.0, -1, 'limit'])
def test_invalid_id(raw, field, limit, bad):
    run = raw['seeds'][1]
    vector = run['predictions']['trial'] if field == 'trial' else run[field]
    vector[-1] = limit if bad == 'limit' else bad
    with pytest.raises(ValueError):
        summarize(raw)
