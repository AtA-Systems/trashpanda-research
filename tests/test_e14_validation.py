import pytest

from scripts.e14_validation import generate
from scripts.e14_scale import panel, api, SEED
from scripts import e14_mod


@pytest.mark.parametrize('arm', ['S', 'J', 'J0'])
def test_share_only_source_computation(arm, monkeypatch):
    rows = panel()[:17]
    model = api(arm).build(arm, SEED, 'cpu').eval()
    calls = []
    run = e14_mod._run

    def count(m, slots):
        calls.append(len(slots.values))
        return run(m, slots)

    monkeypatch.setattr(e14_mod, '_run', count)
    expected = generate(model, rows, 16, optimized=False)
    assert calls == [16, 1] * 4
    calls.clear()
    assert generate(model, rows, 16, optimized=True) == expected
    assert calls == [16, 1] * 2
    calls.clear()
    assert generate(model, rows[::-1], 16, optimized=True) == {k: v[::-1] for k, v in expected.items()}
    assert calls == [16, 1] * 2


@pytest.mark.parametrize('arm', ['M', 'M+'])
def test_lm_panel_parity(arm):
    rows = panel()[:17]
    model = api(arm).build(arm, SEED, 'cpu').eval()
    assert generate(model, rows, 8, optimized=True) == generate(model, rows, 8, optimized=False)
    with pytest.raises(ValueError):
        generate(model.train(), rows, 8, optimized=True)


def test_cached_work_per_panel():
    from collections import Counter
    from scripts import e14_lm
    from scripts.e14_profile import ROUTES
    rows = panel()
    for route in ROUTES:
        lengths = Counter(len(e14_lm.prompt(t, *route)) for t in rows)
        assert lengths == {17: 512, 19: 512, 34: 1024}
        assert sum((length + 7) * n for length, n in lengths.items()) == 33 * len(rows)
