"""COG-EXP-014A only. Pure scheduling, objective budgets and validation decisions."""
import math

from scripts.e14_forecast import verify

ARMS = ('S','J','J0','M','M+')
GRID = ((.0003,.05,.01), (.0001,0.,0.), (.001,.05,.01))
SEEDS = (14300, 14301)
QUALITY = 14400
COST = verify()['endpoints']


def job(size, seed, config, arm):
    if (size not in (16,64) or seed not in (*SEEDS, QUALITY, 14900) or config not in range(len(GRID))
            or arm not in ('prefix', *ARMS) or (arm == 'prefix' or seed not in SEEDS) and config):
        raise ValueError('Unknown calibration trial')
    prefix = 160000 // size
    start = prefix if arm in ('S','J') else 0
    if seed == 14900:
        if arm != 'M+' or size != 64:
            raise ValueError('Invalid drill')
        end = 5
    elif arm == 'prefix':
        end = prefix
    else:
        end = COST['arms'][arm]['C_steps'] * 16 // (size * 4) * 4
    return dict(key=f'b{size}-{seed}-{config}-{arm}', size=size, seed=seed, config=config,
                arm=arm, start=start, end=end, recipe=list(GRID[config]))


def jobs(size, quality=False):
    for c in range(1 if quality else len(GRID)):
        for seed in ((QUALITY,) if quality else SEEDS):
            if not c:
                yield job(size, seed, 0, 'prefix')
            for arm in ARMS:
                yield job(size, seed, c, arm)


def checks(trial):
    """Stage-local milestones rounded up, plus global 250-step checks."""
    start, end = trial['start'], trial['end']
    marks = {start + math.ceil((end-start)*p/100) for p in (10,25,50,75,100)}
    checks = marks | set(range((start//250+1)*250, end, 250))
    # Keep every milestone and at most 4,000 S or 2,000 other updates between durable points.
    return sorted(checks), marks | {s for s in checks if s % (4000 if trial['arm'] == 'S' else 2000) == 0}


def rate(trial, step):
    peak, warmup, _ = trial['recipe']
    length = trial['end']-trial['start']
    n = step-trial['start']
    warm = math.ceil(warmup*length)
    if not 1 <= n <= length:
        raise ValueError('Step outside trial')
    if n <= warm:
        return peak*n/warm
    return peak*(1+math.cos(math.pi*(n-warm-1)/max(1,length-warm-1)))/2


def batch_choice(terminal):
    """Engineering screen, not an inferential claim or comparator selection."""
    gaps = {}
    for arm in ARMS:
        a,b = [terminal[job(size, QUALITY, 0, arm)['key']] for size in (16,64)]
        gaps[arm] = {k:b[k]-a[k] for k in ('paired','all_four')}
    ok = all(g['paired']*100 >= -3*1024 and g['all_four']*100 >= -5*1024 for g in gaps.values())
    return dict(size=64 if ok else 16, gaps_out_of_1024=gaps)


def select(size, terminal):
    result = {}
    for arm in ARMS:
        scores = []
        for c in range(len(GRID)):
            rows = [terminal[job(size, seed, c, arm)['key']] for seed in SEEDS]
            scores.append([sum(row[k] for row in rows) for k in ('paired','all_four')])
        result[arm] = dict(scores_out_of_2048=scores, index=max(range(len(scores)),key=scores.__getitem__))
    return result


def estimate(size, timings, publish_seconds):
    """Conservative gate before tuning using measured quality-phase durations."""
    hours = 0
    for t in jobs(size):
        ref = timings[job(size, QUALITY, 0, t['arm'])['key']]
        checks_, saves = checks(t)
        hours += ((t['end']-t['start'])*ref['step_seconds'] + len(checks_)*ref['eval_seconds']
                  + len(saves)*publish_seconds + 60) / 3600
    return 1.12*hours
