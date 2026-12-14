import hashlib
import json
import subprocess
import sys

import pytest

from scripts.swaps.summary import summarize


@pytest.fixture
def raw():
    seeds = []
    for seed in (12, 7, 9):
        seeds.append(dict(seed=seed, labels=[0] * 4096, groups=None,
                          predictions={'swap': [1, 0, 0, 0] * 1024, 'base': [0, 1, 1, 0] * 1024}))
    return dict(study='core', plan='plan-id', reference='base', seeds=seeds)


def test_paired_counts_and_interval(raw):
    report = summarize(raw)
    assert json.loads(json.dumps(report, allow_nan=False)) == report == summarize(raw)
    assert [report[key] for key in ('study', 'plan', 'reference')] == ['core', 'plan-id', 'base']
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()
    assert report['raw_identity'] == hashlib.sha256(encoded).hexdigest()
    assert set(report['strata']) == {'all'}
    rows = report['strata']['all']
    assert rows['base']['paired_ci_pp'] == [0, 0]
    row = rows['swap']
    assert row['n'] == 12288
    assert row['beneficial_cases'] == 6144
    assert row['harmful_cases'] == row['errors'] == 3072
    assert row['accuracy_pct'] == 75
    assert row['delta_pp'] == 25
    assert [r['seed'] for r in row['per_seed']] == [12, 7, 9]
    assert row['per_seed'][0] == dict(seed=12, harmful_cases=1024, beneficial_cases=2048,
                                      errors=1024, n=4096, accuracy_pct=75, delta_pp=25)
    # Paired differences have variance .75 - .25**2, i.e. a ~1.47 pp half-width.
    low, high = row['paired_ci_pp']
    assert 23.35 < low < 23.7 and 26.3 < high < 26.65


def test_stratified_equal_seed_weights_and_nine_classes(raw):
    raw['study'] = 'composition'
    for run, n in zip(raw['seeds'], (1024, 2048, 3072), strict=True):
        run['groups'] = [0] * n + [1] * (4096 - n)
        run['labels'] = [8] * 4096
        errors = n if n == 3072 else 0
        run['predictions'] = {'base': [8] * 4096, 'swap': [0] * errors + [8] * (4096 - errors)}
    strata = summarize(raw)['strata']
    assert set(strata) == {'seen', 'unseen'}
    assert strata['unseen']['swap']['accuracy_pct'] == 100
    row = strata['seen']['swap']
    assert row['n'] == 6144 and row['errors'] == 3072
    assert row['accuracy_pct'] == pytest.approx(200 / 3)
    assert row['delta_pp'] == pytest.approx(-100 / 3)
    assert row['seed_accuracy_pct'] == [100, 100, 0]
    assert row['seed_delta_pp'] == [0, 0, -100]
    assert row['seed_delta_pp_range'] == [-100, 0]
    assert row['seed_accuracy_pct_range'] == [0, 100]
    assert row['paired_ci_pp'] == pytest.approx([-100 / 3] * 2)


@pytest.mark.parametrize('change', [
    lambda r: r.pop('study'), lambda r: r.update(plan=''), lambda r: r.update(reference='missing'),
    lambda r: r['seeds'].pop(), lambda r: r['seeds'][1].update(seed=12),
    lambda r: r['seeds'][0].pop('groups'), lambda r: r['seeds'][2].update(groups=[0, 1] * 2048),
    lambda r: r['seeds'][0]['labels'].pop(), lambda r: r['seeds'][0].update(labels=[3] * 4096),
    lambda r: r['seeds'][0]['predictions'].pop('swap'),
    lambda r: r['seeds'][1]['predictions']['base'].append(0),
    lambda r: r['seeds'][2]['predictions'].update(swap=[False] * 4096),
    lambda r: r['seeds'][2]['predictions'].update(swap=[-1] * 4096),
])
def test_invalid_raw(raw, change):
    change(raw)
    with pytest.raises(ValueError):
        summarize(raw)


@pytest.mark.parametrize('groups', [[0] * 4096, [0, 2] * 2048, [False, True] * 2048, [1, 0]])
def test_invalid_strata(raw, groups):
    for run in raw['seeds']:
        run['groups'] = groups
    with pytest.raises(ValueError):
        summarize(raw)


def test_module_cli(raw, tmp_path):
    source = tmp_path / 'raw.json'
    output = tmp_path / 'reports' / 'summary.json'
    source.write_text(json.dumps(raw))
    subprocess.run([sys.executable, '-m', 'scripts.swaps.summary', '--raw', source,
                    '--output', output], check=True)
    assert json.loads(output.read_text()) == summarize(raw)
