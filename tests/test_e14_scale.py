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
