"""Offline audit of the inconclusive 13B redo and separate fixed-budget evaluation."""
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev

import pytest

from scripts import evaluate_roles_fixed as fixed, redo_data, role_data, role_stats
from scripts import run_roles_redo as training
from trashpanda.cognition import data
from trashpanda.cognition.tasks import execute
from trashpanda.provenance.core import parse_json

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/cognition/query-roles-redo'
FIXED_RECEIPT = '315168f24c3431b8c6951463b25be0219bbf1d543fb8aa3cac405a8e50ed5690'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(folder, name):
    return parse_json((folder / name).read_bytes())


def receipt(folder, step, status, names):
    done = read(folder, 'complete.json')
    assert done['step'] == step and done['status'] == status
    assert done['files'] == {name: digest(folder / name) for name in names}
    return done


def test_training_history():
    terminal = ARCHIVE / '10000'
    assert digest(terminal / 'complete.json') == fixed.PARENT
    final = read(terminal, 'plan.json')
    sources = ('scripts/run_roles_redo.py', 'scripts/redo_data.py',
               'docs/experiments/cognition-query-roles-redo.md')
    assert final['files'] == {name: digest(ROOT / name) for name in sources}
    assert final['seeds'] == [13100, 13101, 13102]
    assert final['cap'] == 10000 and final['interval'] == 250
    assert set(final['inventory']) == set(training.MODULES)
    assert sum(final['inventory'].values()) == 2_907_730
    initial = final['initial']
    assert set(initial) == {f'{s}-{arm}' for s in final['seeds'] for arm in ('mixed', 'separate')}
    assert all(initial[f'{s}-mixed'] == initial[f'{s}-separate'] for s in final['seeds'])
    seen = set(initial.values())
    assert len(seen) == 3

    history = []
    resume = None
    for step, budget in ((4500, 7200), (7000, 3600), (10000, 7200)):
        folder = ARCHIVE / str(step)
        done = receipt(folder, step, 'inconclusive', ('plan.json', 'curve.json', 'seals.json'))
        plan = read(folder, 'plan.json')
        assert 0 < done['seconds'] < plan['seconds'] <= budget
        assert plan.get('resume') == resume
        # The receipt chain binds earlier protocol and runner versions, not today's files.
        assert set(plan['files']) == set(sources)
        assert plan['files']['scripts/redo_data.py'] == final['files']['scripts/redo_data.py']
        for key in ('revision', 'seeds', 'splits', 'initial', 'inventory', 'cap', 'interval',
                    'torch', 'device', 'gpu', 'cuda', 'vram'):
            assert plan[key] == final[key]
        resume = dict(step=step, parent=digest(folder / 'complete.json'),
                      plan=done['files']['plan.json'], prior_seconds=done['seconds'])
        seals = read(folder, 'seals.json')
        assert seals.keys() == initial.keys()
        assert len(set(seals.values())) == 6 and seen.isdisjoint(seals.values())
        seen.update(seals.values())

        curve = read(folder, 'curve.json')
        assert len(curve) * 250 == step and curve[:len(history)] == history
        for point in curve[len(history):]:
            history.append(point)
            assert point.keys() == initial.keys()
            for row in point.values():
                assert row['step'] == len(history) * 250
                assert 0 < row['seconds'] < done['seconds']
                assert all(isfinite(row[k]) and row[k] >= 0 for k in ('train', 'loss'))
                assert set(row['both']) == set(redo_data.TRAIN_GROUPS)
                assert all(x * 128 in range(129) for x in row['both'].values())
            # Check every possible stop, including windows spanning a resume.
            assert not training.ready(history)
    assert all(len(bytes.fromhex(value)) == 32 for value in seen)


def test_fixed_replay():
    folder = ARCHIVE / 'fixed'
    assert digest(folder / 'complete.json') == FIXED_RECEIPT
    done = receipt(folder, 10000, 'scored', ('plan.json', 'predictions.json', 'summary.json'))
    assert 0 < done['seconds'] < 1800
    terminal = ARCHIVE / '10000'
    parent = read(terminal, 'plan.json')
    plan = read(folder, 'plan.json')
    assert plan['parent'] == digest(terminal / 'complete.json') == fixed.PARENT
    assert plan['step'] == parent['cap'] == 10000
    assert plan['sources'] == {name: digest(ROOT / name) for name in fixed.SOURCES}
    assert plan['seals'] == read(terminal, 'seals.json')
    assert plan['environment'] == {k: parent[k] for k in ('torch', 'cuda', 'gpu', 'vram', 'python')}
    assert plan['revision'] == parent['revision'] and plan['seeds'] == parent['seeds']

    splits = redo_data.generate()
    assert len(splits['train']) == 10000 and all(len(batch) == 8 for batch in splits['train'])
    assert {k: len(v) for k, v in splits['validation'].items()} == dict.fromkeys(redo_data.TRAIN_GROUPS, 128)
    assert {k: data.identity(v) for k, v in splits.items()} == parent['splits']
    assert plan['test'] == parent['splits']['test']
    test = splits['test']
    runs = read(folder, 'predictions.json')
    saved = read(folder, 'summary.json')
    actual = role_stats.summarize(test, runs)
    assert set(saved) == set(role_data.GROUPS)
    for j, group in enumerate(role_data.GROUPS):
        assert actual[group]['arms'] == saved[group]['arms']
        # Independently pair seeds within each world before estimating uncertainty.
        diffs = []
        for i in range(j * 128, (j + 1) * 128):
            gold = [execute(task)[0] for task in test[i][:2]]
            counts = {arm: sum([p['answer'] for p in run[arm][i][:2]] == gold for run in runs)
                      for arm in ('mixed', 'separate')}
            diffs.append((counts['separate'] - counts['mixed']) / 3)
        value = mean(diffs)
        se = stdev(diffs) / sqrt(128)
        margin = NormalDist().inv_cdf(.975) * se
        for result in (actual, saved):
            delta = result[group]['delta']
            assert delta['n'] == 128 and delta['method'] == 'clt' and delta['clusters'] is None
            assert delta['value'] == pytest.approx(value, abs=1e-12)
            assert delta['se'] == pytest.approx(se, abs=1e-12)
            assert delta['ci'] == pytest.approx([value - margin, value + margin], abs=1e-12)
