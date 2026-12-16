"""Offline 14B/P and 14C/C planning. No training, allocation or evaluation."""
import json
from math import ceil, isfinite
from statistics import mean

from scripts import e14_plan as plan
from scripts.e14_forecast import ROOT, verify
from scripts.e14_scale_report import checked

BLOCK = verify()['blocks']
STAGES = ('prefix', *plan.ARMS)


def trials(size, blocks, configs):
    """Pair the stream but never alias endpoint-specific schedule or state."""
    if (type(size) is not int or size not in (16, 64) or type(blocks) is not int
            or not 5 <= blocks <= 100 or not isinstance(configs, dict)
            or set(configs) != set(plan.ARMS)
            or any(type(c) is not int or c not in range(len(plan.GRID)) for c in configs.values())):
        raise ValueError('Expected screened size, 5–100 blocks and one grid index per arm')
    result = []
    for seed in range(14000, 14000 + blocks):
        for endpoint in ('P', 'C'):
            for arm in STAGES:
                config = configs.get(arm, 0)
                # Reuse the calibration resource geometry, not its seed, weights or key.
                geometry = plan.job(size, plan.QUALITY, 0, arm)
                start, end = geometry['start'], geometry['end']
                if endpoint == 'P' and arm != 'prefix':
                    end = 320000 // size
                unit = BLOCK[arm] * (size // 16)
                work = (end - start) // 4 * unit
                total = work + (plan.COST['prefix'] if start else 0)
                if arm != 'prefix':
                    gap = plan.COST['cap'] - total
                    if endpoint == 'C' and not (0 <= gap < unit and 100 * gap <= plan.COST['cap']):
                        raise ValueError('Invalid compute endpoint')
                    if endpoint == 'P' and total != plan.COST['arms'][arm]['P_flops']:
                        raise ValueError('Invalid exposure endpoint')
                result.append(dict(key=f'{endpoint}-b{size}-{seed}-{config}-{arm}',
                                   endpoint=endpoint, seed=seed, sampler_seed=100000 + seed,
                                   size=size, arm=arm, start=start, end=end, config=config,
                                   recipe=list(plan.GRID[config]), stage_flops=work,
                                   standalone_flops=total))
    return result


def checks(group):
    """One endpoint/block: retain stage marks plus whole-budget marks, even pre-fork."""
    if (len(group) != len(STAGES) or {t['arm'] for t in group} != set(STAGES)
            or len({(t['seed'], t['size'], t['endpoint']) for t in group}) != 1):
        raise ValueError('Expected one complete endpoint and seed')
    result = {t['arm']: plan.checks(t) for t in group}
    for t in group:
        if not t['start']:
            continue  # Single-stage jobs already have proportional resource marks.
        exposure = t['endpoint'] == 'P'
        prefix = t['start'] if exposure else plan.COST['prefix']
        total = t['end'] if exposure else t['standalone_flops']
        for p in (10, 25, 50, 75, 100):
            target = (total * p + 99) // 100
            if target <= prefix:
                stage, n = 'prefix', (target * t['start'] + prefix - 1) // prefix
            else:
                stage = t['arm']
                unit = (total - prefix) // (t['end'] - t['start'])
                n = t['start'] + (target - prefix + unit - 1) // unit
            result[stage][1].add(n)
    return {arm: (sorted(set(points) | saves), sorted(saves)) for arm, (points, saves) in result.items()}


def account(size, blocks, timings, publication):
    """Use per-stage seconds/update and seconds/validation at the screened size."""
    if (set(timings) != set(STAGES) or not isfinite(publication) or publication <= 0
            or any(not isfinite(t[a]) or t[a] <= 0 for t in timings.values()
                   for a in ('step_seconds', 'eval_seconds'))):
        raise ValueError('Missing or invalid stage timings')
    # Grid choice affects learning rate, not resource geometry.
    jobs = trials(size, blocks, dict.fromkeys(plan.ARMS, 0))
    result = {}
    for endpoint in ('P', 'C'):
        group = [t for t in jobs if t['endpoint'] == endpoint and t['seed'] == 14000]
        schedule = checks(group)
        updates = evaluations = saves = train = validation = 0
        for t in group:
            arm = t['arm']
            points, durable = schedule[arm]
            n = blocks * (t['end'] - t['start'])
            updates += n
            evaluations += blocks * len(points)
            saves += blocks * len(durable)
            train += n * timings[arm]['step_seconds']
            validation += blocks * len(points) * timings[arm]['eval_seconds']
        result[endpoint] = dict(physical_updates=updates, physical_rows=updates*size,
            logical_rows=blocks*size*sum(t['end'] for t in group if t['arm'] != 'prefix'),
            physical_flops=blocks*sum(t['stage_flops'] for t in group),
            logical_flops=blocks*sum(t['standalone_flops'] for t in group if t['arm'] != 'prefix'),
            checks=evaluations, publications=saves, training_seconds=train,
            validation_seconds=validation, publication_seconds=saves*publication,
            startup_seconds=60*blocks*len(group))
    return result


def feasibility(size, blocks, timings, publication, *, remaining, overhead):
    """Necessary time check only. Supply all non-fit work; reserve shutdown separately."""
    if any(not isfinite(x) or x <= 0 for x in (remaining, overhead)):
        raise ValueError('Supply remaining and non-fit seconds')
    phases = account(size, blocks, timings, publication)
    seconds = sum(v for phase in phases.values() for k, v in phase.items() if k.endswith('_seconds'))
    required = ceil(1.12 * (seconds + overhead)) + 180
    return dict(phases=phases, required_seconds=required, time_fits=required <= remaining)


def scenario(size, blocks=5):
    """Illustrative P2 updates + P3 generation only, not a launch gate."""
    from scripts.e14_p3_report import report
    report()  # Verify P3 digest, scaling and restart receipts before projection.
    cells = checked((ROOT / 'p2.json').read_bytes())
    panels = json.loads((ROOT / 'p3.json').read_bytes())['stages']
    publish = json.loads((ROOT / 'drill.json').read_bytes())['events'][0]['seconds']
    # Use the slowest modular panel as a prefix placeholder until actual timings exist.
    seconds = {a: mean(r['seconds']['optimized']) for a, r in panels.items()}
    seconds['prefix'] = max(seconds.values())
    timings = {a: dict(step_seconds=size/cells['single', a, size]['rows_s'],
                       eval_seconds=seconds[a]) for a in STAGES}
    return account(size, blocks, timings, publish)


if __name__ == '__main__':
    print(json.dumps({size: scenario(size) for size in (16, 64)}, indent=2))
