"""14H proposal: matched full-encoder extensions. No model, data or cloud operations."""
import json
import math
from scripts import e14_lock, e14f_design, e14g_design

ARMS = ('keep-hold', 'keep-cosine', 'fresh-hold', 'fresh-cosine', 'early-hold')
EXTENSION = 8364
BRIDGE = (19228 - 14000)//2
PEAK = .0003
WARM = 64
HOLD = 4*EXTENSION//5
KEYS = tuple(c[1] for c in e14g_design.CASES)


def rate(arm, n):
    """n is the physical update number relative to the old terminal, NOT a route tick."""
    if arm not in ARMS or type(n) is not int or not (1-BRIDGE if arm == 'early-hold' else 1) <= n <= EXTENSION:
        raise ValueError('Unexpected arm or relative update')
    if n <= WARM and arm != 'early-hold':
        return PEAK*n/WARM
    start = WARM if arm.endswith('cosine') else HOLD
    if n <= start:
        return PEAK
    return PEAK*(1+math.cos(math.pi*(n-start)/(EXTENSION-start)))/2


def checks(arm):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    points = {0,64,EXTENSION//2,HOLD,EXTENSION,*range(256,EXTENSION,256)}
    if arm == 'early-hold':
        points.update([-BRIDGE, *range(-256,-BRIDGE,-256)])
    return sorted(points)


def decision(outcomes):
    """Arithmetic only. An independent verifier must establish each Boolean from evidence."""
    if set(outcomes) != set(ARMS) or any(set(v) != set(KEYS) or any(type(x) is not bool for x in v.values())
                                         for v in outcomes.values()):
        raise ValueError('Incomplete or malformed outcomes')
    passes = {a:sum(outcomes[a].values()) for a in ARMS}
    return dict(passes=passes, candidate='keep-hold' if passes['keep-hold'] == 3 else None)


def plan():
    f = e14f_design.design()
    d = {t['key']:t for t in e14_lock.jobs()}
    refits = {t['key']:t for t in e14_lock.refits()+f['jobs']}
    jobs = []
    for case,key,_,slot in e14g_design.CASES:
        t = refits[key]
        old = key.startswith('14D-')
        parent = t['parent_key' if old else 'parent']
        recipe = d[parent]['recipe'] if old else f['recipe']
        routes = d[parent]['sampler_seed'] if old else t['routes']
        if (t['role'] != 'encoder' or (t['start'],t['end'],t['updates']) != (2500,19228,EXTENSION)
                or recipe != [PEAK,.05,.01] or t.get('deck',100000+t['seed']) != 100000+t['seed']):
            raise ValueError('Origin drift')
        for arm in ARMS:
            early = arm == 'early-hold'
            jobs.append(dict(key=f'14H-{case}-{arm}',input=key,parent=parent,language=t['language'],
                             seed=t['seed'],deck=100000+t['seed'],routes=routes,diagnostic_slot=slot,
                             arm=arm,origin=14000 if early else 19228,end=35956,
                             updates=EXTENSION+(BRIDGE if early else 0),
                             initial_optimizer='fresh' if arm.startswith('fresh') else 'restore',
                             saves=([0] if early else [])+[EXTENSION//2,EXTENSION]))
    updates = sum(j['updates'] for j in jobs)
    return dict(study='14H',version=1,status='proposal',software=e14_lock.SOFTWARE,pools=e14_lock.POOLS,
                g1=e14_lock.digest(e14g_design.plan()),primary='keep-hold',batch=64,peak=PEAK,warm=WARM,
                hold_until=HOLD,extension=EXTENSION,checks={a:checks(a) for a in ARMS},jobs=jobs,
                totals=dict(fits=len(jobs),updates=updates,presentations=64*updates,
                            checkpoints=sum(len(j['saves']) for j in jobs),
                            screens=sum(len(checks(j['arm'])) for j in jobs),integration_cells=8*len(jobs)))


if __name__ == '__main__':
    p = plan()
    print(json.dumps(dict(plan=p,plan_sha256=e14_lock.digest(p)),indent=2,allow_nan=False))
