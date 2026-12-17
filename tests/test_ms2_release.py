"""Public aggregate consistency only; never load models or historical panels."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'reports/cognition'


def load(path):
    return json.loads((ROOT / path).read_text())


def test_refit_denominators():
    trials = load('e14e/results.json')
    fresh = [r for r in trials.values() if r['cohort'] == 'fresh']
    assert (len(trials), len(fresh)) == (156, 150)
    assert sum(r['certified'] for r in fresh) == 131
    assert sum(r['flag'] for r in fresh) == 10
    assert not any(r['certified'] and r['flag'] for r in fresh)


def test_all_attempts():
    report = load('e14f/results.json')
    assert report['verdict'] == 'fail'
    assert len(report['encoder_attempts']) == 10 and report['certified_count'] == 9
    cells = report['parent_cells']
    assert len(cells) == 160
    assert [sum(c[k] for c in cells) for k in ('retained', 'broken', 'fixed', 'still_wrong')] == [40809, 87, 11, 53]
    assert all(c['paired'] == c['retained'] + c['fixed'] for c in cells)
    assert [c['job'] for c in cells if c['broken'] > 12] == ['14F-refit-17108'] * 4


def test_interventions_and_repairs():
    rows = load('e14g/localization.json')
    assert len(rows) == 20
    cases = [r['counts'] for r in rows.values() if r['counts'].get('broken', 0) >= 10]
    assert len(cases) == 3
    assert [sum(r[k] for r in cases) for k in ('broken', 'repaired', 'reproduced', 'new_errors')] == [332, 332, 325, 2]
    repair = load('e14g/repair.json')
    assert len(repair['results']) == 18 and sum(r['passed'] for r in repair['results']) == 9
    assert list(repair['arms'].values()) == [3, 3, 3]


def test_diagnostics_are_not_acceptance():
    report = load('e14h/summary.json')
    assert report['status'].startswith('INVALID') and report['formal_error'] == 'Terminal S mismatch'
    runs = report['results']
    assert len(runs) == 15 and not any(r['exact_replay'] for r in runs)
    assert sum(r['meets_numeric_limits_only'] for r in runs) == 13
    assert sum(r['integrates'] for r in runs) == 14
    primary = [r for r in runs if r['arm'] == 'keep-hold']
    assert len(primary) == 3 and all(r['meets_numeric_limits_only'] for r in primary)
    assert sum(r['breaks'] for r in primary) == 2
    assert sum(r['diff']['differing']['slot'] for r in runs) == 501
    assert sum(r['diff']['valid_slots'] for r in runs) == 510
    for r in runs:
        for name in ('fit', 'reload', 'V'):
            values = r[name]
            assert values['passed'] == (values['loss'] < .001 and values['peak'] < .005 and not values['wrong'])
        assert r['fit']['passed'] == r['reload']['passed']
    checks = report['cpu_checks']['runs']
    assert len(checks) == 15 and all(r['agrees_S'] and r['agrees_V'] for r in checks)
    replay = report['validation_replay']
    assert {r['key'] for r in replay} == {r['key'] for r in runs}
    assert sum(c['exact'] for r in replay for c in r['cells']) == 120
    traces = load('e14h/dispatch.json')
    assert len(traces) == 15 and not any(t['valid_diffs'] for t in traces)
