from collections import Counter

from scripts import e14_scale as scale


def test_synthetic_scale_schedule():
    plan = list(scale.schedule())
    assert len(set(plan)) == len(plan) == 67
    assert Counter(mode for mode, _, _ in plan) == dict(single=30, serial=6, concurrent=6, decode=25)
    assert all(size == 16 for mode, _, size in plan if mode in ('serial', 'concurrent'))
    assert all(arm != 'prefix' for mode, arm, _ in plan if mode == 'decode')
    panel = scale.panel()
    assert len(panel) == 2048 and panel == scale.panel()
    for size in scale.SIZES:
        rows = scale.training_rows(1, size, 0)
        assert len(rows) == size and rows[:16] == scale.training_rows(1, 16, 0)
        assert rows != scale.training_rows(1, size, 1)
        assert sum(t['family'] == 'variables' for t in rows) == size // 4
        assert len(panel) % size == 0


def test_immutable_pilot_and_projections():
    import pytest
    from scripts import e14_scale_report as report
    raw = (report.ROOT / 'p2.json').read_bytes()
    with pytest.raises(ValueError, match='transfer'):
        report.checked(raw + b' ')
    cells = report.checked(raw)
    assert set(cells) == set(scale.schedule())
    summary = report.summarize(cells)
    for arm in scale.STAGES:
        assert cells['single', arm, 16]['hashes'][0] == cells['serial', arm, 16]['hashes'][0]
        assert summary['two_lanes'][arm]['identical']
    for size, result in summary['sizes'].items():
        assert not any(result['mismatches'].values())
        assert set(result['update_hours']) == set(result['decode_hours']) == {'tuning', 'P', 'C'}
        # Five P seeds: 10k prefix, 10k each S/J and 20k each answer-only or LM.
        seconds = sum((10000 if a in ('prefix', 'S', 'J') else 20000) * 16 * 5
                      / cells['single', a, size]['rows_s'] for a in scale.STAGES)
        assert result['update_hours']['P'] == pytest.approx(seconds / 3600)
    cells['single', 'J', 512] = {'oom': True, 'peak_bytes': 1}
    assert report.summarize(cells)['sizes'][512]['update_hours'] == {}
