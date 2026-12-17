"""14E prospective encoder refits; no dependency on a provisioning service."""
import math
from scripts import e14_lock as lock, e14_plan

ARMS = ('baseline', 'worst', 'stable', 'depth', 'narrow')
CHECKS = (4000, 6000, 8000, 10864, 14000, 17000, 19228)
SAVES = (10864, 19228)


def trials():
    parents = [t for t in lock.jobs() if t['arm'] == 'S' and t['endpoint'] == 'C']
    def make(i, seed, language, arm, cohort):
        p = parents[i]
        return dict(key=f'E-{cohort}-{seed}-{language}-{arm}', seed=seed, language=language,
                    arm=arm, cohort=cohort, role='encoder', parent_key=p['key'],
                    parent_seed=p['seed'], start=p['start'], end=p['end'], size=64, updates=8364)
    # Three new independent refits per language within each of five parent blocks.
    fresh = [(i, 16000+10*j+2*i+lang, ('en', 'es')[lang])
             for j in range(3) for i in range(5) for lang in range(2)]
    result = [make(*row, 'baseline', 'fresh') for row in fresh]
    # Deliberately enriched, not part of the prospective denominator. Never rerun D.
    result += [make(i, 15001+4*i, 'es', arm, 'challenge')
               for i in (0, 2) for arm in ARMS[1:4]]
    for idx, row in enumerate(fresh):
        result.extend(make(*row, ARMS[1+(idx+j)%3], 'fresh') for j in range(3))
    result += [make(*row, 'narrow', 'fresh') for row in fresh]
    return result


def rate(parent, arm, step):
    original = e14_plan.rate(parent, step)
    if arm != 'stable':
        return original
    peak, warmup, _ = parent['recipe']
    n, length = step-parent['start'], parent['end']-parent['start']
    if n <= math.ceil(warmup*length):
        return original
    hold = math.floor(.8 * length)
    return peak if n <= hold else peak*(1+math.cos(math.pi*(n-hold)/(length-hold)))/2


def certified(local):
    return (local['loss'] < .001 and local['max_slot_mse'] < .005
            and local['wrong_validity'] == 0)
