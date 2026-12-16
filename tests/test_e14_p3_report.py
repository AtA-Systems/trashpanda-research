import pytest

from scripts.e14_p3_report import report


def test_p3_evidence():
    r = report()
    assert r[128]['total'] == pytest.approx(16.7000276572)
    for size in (16,64,128):
        assert sum(p['generation_hours'] for p in r[size]['phases'].values()) == pytest.approx(6.996551183)
    assert r[16]['screen']['checkpoints'] == 88
    assert r[64]['screen']['checkpoints'] == 42
    assert r[16]['sweep']['checkpoints'] == 492
    assert r[64]['sweep']['checkpoints'] == 228
