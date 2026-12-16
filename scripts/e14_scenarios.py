"""Offline E14 projections with hypothetical validation-only speedups."""
from itertools import product
from math import isfinite

from scripts.e14_forecast import ROOT, forecast, verify
from scripts.e14_scale_report import checked, summarize


def scenario(train_size, lm_speedup, mod_speedup):
    """Project phase hours at fixed training row budgets and full panel counts."""
    if train_size not in (64, 128):
        raise ValueError('Expected train size 64 or 128')
    if not all(isfinite(s) and s > 0 for s in (lm_speedup, mod_speedup)):
        raise ValueError('Speedups must be finite and positive')
    cells = checked((ROOT / 'p2.json').read_bytes())
    updates = summarize(cells)['sizes'][train_size]['update_hours']
    result = {}
    for phase, work in forecast(verify()).items():
        lm_seconds = mod_seconds = 0.0
        for arm, panels in work['panels_by_arm'].items():
            seconds = panels * sum(cells['decode', arm, 512]['seconds'])
            if arm in ('M', 'M+'):
                lm_seconds += seconds
            else:
                mod_seconds += seconds
        lm = lm_seconds / 3600 / lm_speedup
        mod = mod_seconds / 3600 / mod_speedup
        update = updates[phase]
        result[phase] = dict(update_hours=update, lm_hours=lm, mod_hours=mod,
                             total_hours=update + lm + mod)
    return result


def main():
    print('Projected hours; hypothetical validation speedups (not measured), decode batch 512')
    print('train  LMx  modx  phase    update      LM     mod   total')
    for size, lm, mod in product((64, 128), (3, 5, 8), (1, 1.5)):
        phases = scenario(size, lm, mod)
        for phase, row in phases.items():
            print(f'{size:5} {lm:4} {mod:5}  {phase:7} {row["update_hours"]:7.2f} '
                  f'{row["lm_hours"]:7.2f} {row["mod_hours"]:7.2f} {row["total_hours"]:7.2f}')
        print(f'{"All phases":>49} {sum(r["total_hours"] for r in phases.values()):7.2f}')


if __name__ == '__main__':
    main()
