import hashlib
import json
import sys

import numpy as np
import pytest

from scripts.swaps import transfer_stats as stats


@pytest.fixture
def raw():
    seeds = []
    for seed in (2, 0, 1):
        labels = list(range(seed, seed + 32)) * 128
        predictions = {f'{d}/{c}': labels.copy() for d in ('AB', 'BA') for c in stats.CONDITIONS}
        seeds.append(dict(seed=seed, labels=labels, predictions=predictions))
    return dict(plan='pilot', study='transfer', seeds=seeds, metadata={'trial': 6})


def test_scores_and_audit(raw):
    assert stats.CONDITIONS == ('self', 'raw', 'k8', 'k16', 'k24', 'k32', 'full', 'shuffled', 'ols16')
    for run in raw['seeds']:
        p = run['predictions']
        p['AB/raw'] = [63] * 4096
        p['AB/k16'][:2048] = [63] * 2048
        p['BA/k16'][:2048 * run['seed']] = [63] * (2048 * run['seed'])
    report = stats.summarize(raw)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    encoded = json.dumps(raw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert report['raw_identity'] == hashlib.sha256(encoded).hexdigest()
    assert (report['study'], report['plan']) == ('transfer', 'pilot')
    rows = report['rows']
    assert set(rows) == {f'{d}/{c}' for d in ('AB', 'BA', 'both') for c in stats.CONDITIONS}
    assert rows['AB/k16']['delta_pp'] == 50
    assert rows['BA/k16']['delta_pp'] == -50
    assert rows['BA/k16']['paired_ci_pp'] == [-50, -50]
    row = rows['both/k16']
    assert row['accuracy_pct'] == 50
    assert row['seed_accuracy_pct'] == [75, 50, 25]
    assert row['seed_meanings_above_50'] == [32, 0, 0]
    assert row['seed_meaning_accuracy_pct'] == [
        {str(i): pct for i in range(seed, seed + 32)} for seed, pct in enumerate((75, 50, 25))]
    assert row['delta_pp'] == 0
    assert row['paired_ci_pp'] == [0, 0]


def test_paired_whole_meaning_bootstrap(raw):
    for run in raw['seeds']:
        p = run['predictions']
        for direction in ('AB', 'BA'):
            for i, label in enumerate(run['labels']):
                # Opposite signed effects across directions; interleaved noise replicas.
                hit = (label - run['seed'] < 16) == (direction == 'AB')
                p[f'{direction}/k8'][i] = label if hit else 63
                p[f'{direction}/raw'][i] = 63 if hit else label
    rows = stats.summarize(raw)['rows']
    rng = np.random.default_rng(0)
    hits = sum((rng.choice(32, (4000, 32)) < 16).sum(axis=1) for _ in range(3))
    expected = np.quantile(200 * hits / 96 - 100, [.025, .975])
    assert rows['AB/k8']['paired_ci_pp'] == pytest.approx(expected)
    assert rows['BA/k8']['paired_ci_pp'] == pytest.approx(-expected[::-1])
    assert rows['both/k8']['paired_ci_pp'] == [0, 0]
    assert rows['AB/raw']['paired_ci_pp'] == [0, 0]
    assert rows['AB/k8']['seed_meanings_above_50'] == [16] * 3
    assert rows['AB/k8']['seed_meaning_accuracy_pct'][2]['17'] == 100
    assert rows['AB/k8']['seed_meaning_accuracy_pct'][2]['18'] == 0


@pytest.mark.parametrize('change', [
    lambda r: r.update(study='other'), lambda r: r.update(plan=' '),
    lambda r: r['seeds'].pop(), lambda r: r['seeds'][0].update(seed=1),
    lambda r: r['seeds'][0].update(seed=3), lambda r: r['seeds'][2].update(seed=True),
    lambda r: r['seeds'][0]['labels'].pop(),
    lambda r: r['seeds'][0]['labels'].__setitem__(0, 3),
    lambda r: r['seeds'][0].update(labels=list(range(64)) * 64),
    lambda r: r['seeds'][0].update(labels=list(range(-1, 31)) * 128),
    lambda r: r['seeds'][0]['predictions'].pop('BA/ols16'),
    lambda r: r['seeds'][0]['predictions'].update(extra=[0] * 4096),
    lambda r: r['seeds'][0]['predictions']['AB/full'].pop(),
    lambda r: r['seeds'][0]['predictions']['BA/self'].__setitem__(0, 64),
    lambda r: r['seeds'][0]['predictions']['AB/k24'].__setitem__(0, False),
])
def test_invalid(raw, change):
    change(raw)
    with pytest.raises(ValueError):
        stats.summarize(raw)


def test_cli_exclusive_output(raw, tmp_path, monkeypatch):
    source = tmp_path / 'raw.json'
    output = tmp_path / 'results' / 'summary.json'
    source.write_text(json.dumps(raw))
    monkeypatch.setattr(sys, 'argv', ['transfer_stats', '--raw', str(source), '--output', str(output)])
    stats.main()
    assert json.loads(output.read_text()) == stats.summarize(raw)
    output.write_text('keep')
    with pytest.raises(FileExistsError):
        stats.main()
    assert output.read_text() == 'keep'
