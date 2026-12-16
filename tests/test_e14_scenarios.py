from itertools import product

import pytest

from scripts.e14_forecast import ROOT, forecast, verify
from scripts.e14_scale_report import checked, summarize
from scripts.e14_scenarios import main, scenario


@pytest.mark.parametrize('size', [64, 128])
def test_full_workload(size):
    cells = checked((ROOT / 'p2.json').read_bytes())
    sizes = summarize(cells)['sizes']
    phases = scenario(size, 1, 1)
    assert set(phases) == {'tuning', 'P', 'C'}
    for phase, work in forecast(verify()).items():
        row = phases[phase]
        assert row['update_hours'] == sizes[size]['update_hours'][phase]
        panels = work['panels_by_arm']
        modular = sum(panels[a] * 8192 / cells['decode', a, 512]['rows_s']
                      for a in ('S', 'J', 'J0')) / 3600
        assert row['mod_hours'] == pytest.approx(modular)
        assert row['lm_hours'] + modular == pytest.approx(sizes[512]['decode_hours'][phase])


def test_validation_only_grid():
    baseline = scenario(64, 1, 1)
    for size, lm, mod in product((64, 128), (3, 5, 8), (1, 1.5)):
        updates = scenario(size, 1, 1)
        rows = scenario(size, lm, mod)
        for phase, base in baseline.items():
            update = updates[phase]['update_hours']
            l = base['lm_hours'] / lm
            m = base['mod_hours'] / mod
            assert rows[phase] == pytest.approx(dict(update_hours=update, lm_hours=l,
                                                    mod_hours=m, total_hours=update + l + m))


def test_grid_output(capsys):
    main()
    output = capsys.readouterr().out
    assert 'hypothetical' in output
    assert output.count('All phases') == 12
